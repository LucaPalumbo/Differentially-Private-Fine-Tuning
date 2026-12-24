# Risultati BERT-tiny su GLUE

Risultati preliminari dei quattro dataset con un solo seed configurato (`42`) per combinazione. Il modello è `prajjwal1/bert-tiny`. Tutte le run complete riportano una Tesla T4.

La griglia comprende **64 run complete**, una per ciascuna combinazione di dataset, metodo e regime. Ho verificato la copertura della griglia, l'assenza di duplicati, le dimensioni degli split e il budget registrato nei file.

## Accuracy per il foglio di consegna

Valori in percentuale sulle validation ufficiali, calcolati alla fine della terza epoca. Per la singola riga MNLI del foglio uso `validation_matched`. Il grassetto indica il massimo osservato nella riga. `Solo head` corrisponde a `last-layer-finetuning`, ossia classificatore lineare addestrato sopra BERT congelato. I conteggi della prima riga includono il classificatore e valgono per i task binari. Per MNLI si aggiungono **129 parametri** a ogni colonna perché il classificatore ha tre uscite.

[Modello del foglio di consegna](https://docs.google.com/spreadsheets/d/1sAZJUNLvtbIknsPM-SFzjZy1WWpuFZyu4JKxvAnE7UY/edit?usp=sharing)

### ε = 8

| Dataset | Soft prompt | Prefix | LoRA | Full FT | Solo head | Soft prompt + LoRA | Prefix + LoRA | (IA)³ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Parametri addestrabili | 1.538 | 5.378 | 4.354 | 4.369.666 | 258 | 5.634 | 9.474 | 1.794 |
| SST-2 | 71.90 | 69.15 | 73.74 | 59.63 | 70.53 | **74.66** | 74.43 | 71.56 |
| QNLI | 71.85 | 67.75 | 73.82 | 69.98 | 67.91 | 74.61 | **75.27** | 72.36 |
| QQP | 71.37 | 71.25 | 73.16 | 73.74 | 71.81 | **74.31** | 73.47 | 72.03 |
| MNLI | 52.66 | 45.60 | 58.08 | 57.84 | 45.17 | 57.90 | **58.50** | 53.35 |

### ε = ∞

| Dataset | Soft prompt | Prefix | LoRA | Full FT | Solo head | Soft prompt + LoRA | Prefix + LoRA | (IA)³ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Parametri addestrabili | 1.538 | 5.378 | 4.354 | 4.369.666 | 258 | 5.634 | 9.474 | 1.794 |
| SST-2 | 72.82 | 70.07 | 77.29 | **82.57** | 69.72 | 77.06 | 76.83 | 73.85 |
| QNLI | 72.54 | 69.65 | 73.60 | **78.16** | 68.06 | 75.60 | 73.66 | 75.51 |
| QQP | 71.22 | 71.55 | 75.99 | **84.08** | 70.24 | 76.72 | 76.49 | 73.09 |
| MNLI | 54.90 | 55.58 | 61.61 | **69.67** | 44.50 | 61.92 | 61.69 | 57.71 |

## Metriche supplementari

| Metrica e regime (%) | Soft prompt | Prefix | LoRA | Full FT | Solo head | Soft prompt + LoRA | Prefix + LoRA | (IA)³ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MNLI mismatched accuracy, ε = 8 | 54.66 | 45.27 | 59.97 | 59.66 | 44.77 | 60.08 | **60.61** | 54.48 |
| QQP F1 classe positiva, ε = 8 | 65.90 | 63.90 | 69.40 | 69.67 | 62.25 | 68.99 | **69.80** | 68.94 |
| MNLI mismatched accuracy, ε = ∞ | 56.05 | 57.62 | 62.75 | **70.55** | 44.64 | 63.19 | 63.21 | 59.71 |
| QQP F1 classe positiva, ε = ∞ | 67.86 | 67.34 | 72.80 | **80.54** | 65.57 | 73.10 | 72.90 | 70.17 |

## Budget e tempi

L’accountant RDP ha riportato un valore sotto 8 in tutte le 32 run DP, con δ = 10⁻⁶. Per ogni dataset il valore è lo stesso per gli otto metodi.

| Dataset | Esempi di training | Esempi di validazione | ε effettivo |
| --- | ---: | ---: | ---: |
| SST-2 | 67.349 | 872 | 7.993107 |
| QNLI | 104.743 | 5.463 | 7.997639 |
| QQP | 363.846 | 40.430 | 7.999591 |
| MNLI | 392.702 | 9.815 / 9.832 | 7.999887 |

La somma del tempo di training registrato è **2,47 ore senza DP** e **7,74 ore con DP**. Sono circa **3,14×** per l'insieme dei run privati. Il totale usa il campo `training_seconds`, che esclude tokenizzazione, valutazione, scrittura dei checkpoint e attese tra sessioni.

## Prima interpretazione

- **Senza DP il full fine-tuning guida tutte e quattro le righe.** L'accuracy va dal 69,67% di MNLI matched all'84,08% di QQP. Rispetto a `head_only`, il guadagno è tra 10,10 punti su QNLI e 25,17 su MNLI matched. La rappresentazione congelata di BERT-tiny lascia quindi ampio margine all'adattamento, soprattutto su MNLI.
- **Con DP i migliori punteggi per accuracy sono degli ibridi.** Soft prompt + LoRA guida SST-2 (74,66%) e QQP (74,31%). Prefix + LoRA guida QNLI (75,27%) e MNLI matched (58,50%). Rispetto a LoRA da sola, il margine dei vincitori è fra **0,42 e 1,45 punti**. Con un seed questi scarti restano preliminari. Su QQP con DP, prefix + LoRA guida l'F1 della classe positiva (69,80%), mentre soft prompt + LoRA guida l'accuracy.
- **Il principale risultato da approfondire è il full fine-tuning privato su SST-2.** Passa da 82,57% a 59,63% (−22,94 punti) e si ferma sotto `head_only` privato (70,53%). Il calo del full fine-tuning sugli altri dataset è tra 8,18 e 11,83 punti in accuracy, usando MNLI matched. La run SST-2 è completa, usa i 67.349 esempi attesi e ha lo stesso budget registrato delle altre run private sul dataset. Dai soli score finali non si può stabilire se abbia contato soprattutto il learning rate, il clipping, il rumore o la variabilità della run.
- **Alcune accuracy aumentano leggermente con DP.** Per esempio, `head_only` su QQP passa da 70,24% a 71,81%, mentre l'F1 positivo scende da 65,57% a 62,25%. È un caso in cui guardare solo l'accuracy cambierebbe la lettura. Il setup privato modifica rumore, clipping e campionamento. I singoli confronti non isolano l'effetto di uno solo di questi fattori.

I punteggi assoluti sono inferiori a quelli della Tabella 1 di *Flocks of Stochastic Parrots*. Il paper usa RoBERTa, con impostazioni di training e privacy differenti, tra cui batch più grandi. Una somiglianza qualitativa è che su SST-2 il calo con DP è più marcato per il full fine-tuning che per LoRA. [Paper di riferimento](../DifferentiallyPrivatePromptsForLLMs.pdf)

## Verifica successiva

La prima replica utile è **SST-2 full fine-tuning con DP**, mantenendo la configurazione e aggiungendo due seed. Con lo stesso budget di repliche, controllerei anche LoRA e i due ibridi per vedere se il vantaggio osservato si ripete. Se il calo del full fine-tuning persiste, si può confrontare una piccola griglia di learning rate o clipping su un sottoinsieme del training destinato al tuning, lasciando la validation ufficiale alla valutazione finale.

I valori vengono dai file `../output/*/metrics.json`. Le configurazioni sono nel [piano delle run](configs/runs.yaml) e nel [file degli iperparametri](configs/hparams.yaml).
