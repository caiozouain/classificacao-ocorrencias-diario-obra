# Classificação de Ocorrências em Diário de Obra com NLP

Projeto de NLP aplicado à classificação de ocorrências de diário de obra quanto ao risco de impacto no prazo.

A proposta é transformar textos operacionais de acompanhamento de obra em uma sinalização estruturada de risco, ajudando a priorizar registros que merecem atenção do planejamento ou da gestão da obra.

## Contexto

Diários de obra concentram informações importantes sobre o andamento dos serviços, como paralisações, falta de material, interferências entre equipes, pendências técnicas, restrições climáticas e retrabalho.

Apesar disso, esses registros muitas vezes ficam apenas como histórico textual. Este projeto busca estruturar parte dessa informação por meio de um modelo de classificação textual.

A base utilizada é autoral, com textos e campos inspirados em ocorrências comuns de acompanhamento de obras.

## Objetivo

Classificar automaticamente textos de ocorrências de diário de obra em:

```text
0 = sem risco relevante de impacto no prazo
1 = com risco de impacto no prazo
```

O foco do projeto é aplicar técnicas de NLP para identificar sinais de risco diretamente no texto da ocorrência.

## Estrutura do projeto

```text
classificacao-ocorrencias-diario-obra/
├── data/
│   └── raw/
│       └── diario_obra_ocorrencias.csv
├── models/
│   └── modelo_classificacao_ocorrencias.pkl
├── notebooks/
│   ├── 01_eda.ipynb
│   └── 02_modelagem.ipynb
├── README.md
├── requirements.txt
└── .gitignore
```

## Notebooks

### `01_eda.ipynb`

Realiza a análise exploratória da base de ocorrências de diário de obra.

O notebook avalia a estrutura da base, a distribuição da variável-alvo, exemplos de textos por classe, tamanho das ocorrências, termos frequentes e padrões de risco por contexto da obra.

Também é feita uma etapa exploratória de pré-processamento textual, com normalização para minúsculas, remoção de acentos, remoção de pontuação e remoção de stopwords.

### `02_modelagem.ipynb`

Treina modelos de classificação para prever `risco_impacto_prazo` a partir da coluna `texto_ocorrencia`.

Foram comparadas diferentes abordagens de representação textual:

* baseline com `DummyClassifier`;
* Bag of Words com regressão logística;
* TF-IDF com regressão logística;
* TF-IDF com n-grams e regressão logística;
* TF-IDF com n-grams e Naive Bayes.

O modelo final foi salvo com o pipeline completo, incluindo vetorização do texto e classificador.

## Variável-alvo

A variável prevista pelo modelo é:

```text
risco_impacto_prazo
```

Ela indica se a ocorrência apresenta risco de impacto no prazo da obra.

## Entrada principal do modelo

A entrada principal é:

```text
texto_ocorrencia
```

As demais colunas de contexto, como `tipo_obra`, `fase_obra`, `servico`, `ambiente`, `turno` e `clima`, foram mantidas para análise exploratória, mas não foram utilizadas como features nesta primeira versão. A decisão mantém o foco do projeto na classificação textual.

## Técnicas aplicadas

O projeto aplica conceitos de NLP e classificação supervisionada, incluindo:

* normalização de texto;
* remoção de acentos;
* remoção de pontuação;
* remoção de stopwords;
* Bag of Words;
* TF-IDF;
* n-grams;
* regressão logística;
* Naive Bayes;
* matriz de confusão;
* métricas de classificação.

## Resultados

Os modelos supervisionados superaram o baseline simples.

O melhor desempenho foi obtido com `Bag of Words + Logistic Regression`, com F1-score próximo de 0,93 no conjunto de teste.

| Modelo                                 | Accuracy | Precision | Recall | F1-score |
| -------------------------------------- | -------: | --------: | -----: | -------: |
| Bag of Words + Logistic Regression     |   0,9467 |    0,9386 | 0,9224 |   0,9304 |
| TF-IDF + n-grams + Logistic Regression |   0,9433 |    0,9608 | 0,8879 |   0,9238 |
| TF-IDF + Logistic Regression           |   0,9417 |    0,9498 | 0,8966 |   0,9224 |
| TF-IDF + n-grams + Naive Bayes         |   0,9383 |    0,9412 | 0,8966 |   0,9183 |
| Dummy Classifier                       |   0,6167 |    0,0000 | 0,0000 |   0,0000 |

A matriz de confusão indicou bom desempenho nas duas classes, com poucos erros no conjunto de teste.

Como o objetivo é sinalizar ocorrências com risco de impacto no prazo, a classe `Com risco` é especialmente importante. Nesse caso, interessa observar principalmente quantas ocorrências críticas foram corretamente identificadas e quantas passaram sem alerta.

## Exemplo de aplicação

Entrada:

```text
Equipe de forro aguardou liberação da frente devido à pendência de instalações elétricas.
```

Saída esperada:

```text
Classificação: COM RISCO de impacto no prazo
```

## Tecnologias utilizadas

* Python
* pandas
* numpy
* matplotlib
* scikit-learn
* nltk
* joblib
* Jupyter Notebook

## Como executar

Clone o repositório e instale as dependências:

```bash
pip install -r requirements.txt
```

Depois, execute os notebooks na ordem:

```text
01_eda.ipynb
02_modelagem.ipynb
```

## Observação sobre os dados

A base utilizada é autoral e foi estruturada para fins de estudo e portfólio, com textos e campos inspirados em rotinas de acompanhamento, registro e controle de obras.

## Possíveis melhorias futuras

* testar modelos com embeddings;
* avaliar classificadores adicionais;
* aplicar validação cruzada;
* incluir variáveis de contexto no modelo;
* criar uma interface simples para classificação de novas ocorrências;
* expandir a base com novos tipos de registros e serviços.
