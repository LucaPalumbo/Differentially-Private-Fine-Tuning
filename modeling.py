import torch
from torch import nn
from transformers import BertModel


class LoRALinear(nn.Module):
    def __init__(self, base, rank, alpha):
        super().__init__()
        self.base = base
        self.down = nn.Linear(base.in_features, rank, bias=False)
        self.up = nn.Linear(rank, base.out_features, bias=False)
        nn.init.zeros_(self.up.weight)
        self.scale = alpha / rank

    def forward(self, inputs):
        return self.base(inputs) + self.up(self.down(inputs)) * self.scale


class IA3Linear(nn.Module):
    def __init__(self, base, *, scale_input=False):
        super().__init__()
        self.base = base
        self.scale_input = scale_input
        width = base.in_features if scale_input else base.out_features
        self.scale = nn.Embedding(1, width, _weight=base.weight.new_ones((1, width)))

    def forward(self, inputs):
        # A lookup per example lets Opacus track per-example scale gradients.
        ids = torch.zeros((inputs.shape[0], 1), dtype=torch.long, device=inputs.device)
        scale = self.scale(ids)
        if self.scale_input:
            return self.base(inputs * scale)
        return self.base(inputs) * scale


class PrefixAttention(nn.Module):
    """Supply trainable K/V as a prefix to BERT's eager self-attention."""

    def __init__(self, attention, length, hidden_size, init_std):
        super().__init__()
        self.attention = attention
        self.key = nn.Embedding(length, hidden_size)
        self.value = nn.Embedding(length, hidden_size)
        nn.init.normal_(self.key.weight, std=init_std)
        nn.init.normal_(self.value.weight, std=init_std)

    def forward(
        self, hidden_states, attention_mask, head_mask, encoder_hidden_states,
        encoder_attention_mask, past_key_value, output_attentions,
    ):
        batch_size = hidden_states.shape[0]
        ids = torch.arange(self.key.num_embeddings, device=hidden_states.device)
        ids = ids.unsqueeze(0).expand(batch_size, -1)
        key = self.attention.transpose_for_scores(self.key(ids))
        value = self.attention.transpose_for_scores(self.value(ids))
        if attention_mask is not None:
            prefix_mask = attention_mask.new_zeros(
                (*attention_mask.shape[:-1], self.key.num_embeddings)
            )
            attention_mask = torch.cat((prefix_mask, attention_mask), dim=-1)
        return self.attention(
            hidden_states, attention_mask, head_mask, encoder_hidden_states,
            encoder_attention_mask, (key, value), output_attentions,
        )


class BertClassifier(nn.Module):
    def __init__(self, config, num_labels, backbone=None):
        super().__init__()
        self.bert = backbone if backbone is not None else BertModel.from_pretrained(
            config["model"],
            revision=config["model_revision"],
            add_pooling_layer=False,
            attn_implementation="eager",
        )
        self.bert.requires_grad_(config["method"] == "full")
        bert_config = self.bert.config
        hidden_size = bert_config.hidden_size
        components = config["components"]

        for layer in self.bert.encoder.layer:
            attention = layer.attention.self
            if "lora" in components:
                lora = components["lora"]
                attention.query = LoRALinear(attention.query, **lora)
                attention.value = LoRALinear(attention.value, **lora)
            if "ia3" in components:
                attention.key = IA3Linear(attention.key)
                attention.value = IA3Linear(attention.value)
                layer.output.dense = IA3Linear(layer.output.dense, scale_input=True)
            if "prefix" in components:
                layer.attention.self = PrefixAttention(
                    attention, components["prefix"]["length"],
                    hidden_size, bert_config.initializer_range,
                )

        self.prompt = None
        if "soft_prompt" in components:
            length = components["soft_prompt"]["length"]
            if length + config["max_input_length"] > bert_config.max_position_embeddings:
                raise ValueError("Text and soft prompt exceed BERT's position limit")
            self.prompt = nn.Embedding(length, hidden_size)
            nn.init.normal_(self.prompt.weight, std=bert_config.initializer_range)
        self.dropout = nn.Dropout(bert_config.hidden_dropout_prob)
        self.classifier = nn.Linear(hidden_size, num_labels)
        nn.init.normal_(self.classifier.weight, std=bert_config.initializer_range)
        nn.init.zeros_(self.classifier.bias)

    def forward(self, input_ids, attention_mask, token_type_ids):
        cls_position = 0
        inputs = {"input_ids": input_ids}
        if self.prompt is not None:
            cls_position = self.prompt.num_embeddings
            ids = torch.arange(cls_position, device=input_ids.device)
            ids = ids.unsqueeze(0).expand(input_ids.shape[0], -1)
            embeddings = self.bert.get_input_embeddings()(input_ids)
            inputs = {"inputs_embeds": torch.cat((self.prompt(ids), embeddings), dim=1)}
            attention_mask = torch.cat((torch.ones_like(ids), attention_mask), dim=1)
            token_type_ids = torch.cat((torch.zeros_like(ids), token_type_ids), dim=1)

        # Opacus needs one positional embedding lookup per example.
        positions = torch.arange(attention_mask.shape[1], device=input_ids.device)
        positions = positions.unsqueeze(0).expand_as(attention_mask)
        hidden = self.bert(
            **inputs, attention_mask=attention_mask, token_type_ids=token_type_ids,
            position_ids=positions,
        ).last_hidden_state
        return self.classifier(self.dropout(hidden[:, cls_position]))
