# Previsão de Turnover (Employee Attrition Prediction)

**[English version](README.en.md)** · Português (Brasil)

Prever quais funcionários correm risco de sair da empresa — e, mais importante, entender **por quê** — com análise exploratória e Machine Learning em Python.

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white)

## Problema de negócio

Turnover é um dos problemas mais caros do RH: recrutamento, integração e perda de produtividade custam uma fração grande do salário anual do cargo — e piora quando quem sai é experiente. A maioria das empresas só reage *depois* do pedido de demissão. Este projeto responde duas perguntas:

1. **Quem está em risco?** Dá para estimar a probabilidade de saída de cada funcionário a partir de dados de RH (cargo, salário, tempo de empresa, hora extra, satisfação)?
2. **Por quê?** Quais fatores puxam o turnover e o que o RH consegue fazer na prática?

Vindo da área de RH/gestão, construí este projeto para conectar o modelo a decisões reais — carga de trabalho, integração, faixas salariais e instrumentos de retenção — e não só maximizar uma métrica.

## Dataset

**IBM HR Analytics Employee Attrition & Performance** — dataset **fictício criado por cientistas de dados da IBM** (1.470 funcionários × 35 colunas; taxa de turnover de **16,1%**). Não descreve funcionários reais de nenhuma empresa.

- Fonte: [Kaggle](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset)
- O CSV **não é redistribuído** neste repositório; o código baixa em tempo de execução para `data/` (veja [`data/SOURCE.md`](data/SOURCE.md)).

## Principais achados (EDA)

![Turnover por hora extra e cargo](images/attrition_by_overtime_and_role.png)

- **Hora extra é o sinal categórico mais forte:** quem faz hora extra sai a **30,5%**, cerca de **3×** a taxa de quem não faz (10,4%).
- **Representantes de vendas são o cargo de maior risco (39,8%)**, seguidos por técnicos de laboratório (23,9%) e RH (23,1%). Diretores de pesquisa (2,5%) e gerentes (4,9%) raramente saem. Vendas é o departamento com maior turnover (20,6% vs. 13,8% em P&D).
- **O primeiro ano é crítico:** turnover de **34,9%** com 0–1 ano de empresa, caindo para 8,1% após 10+ anos.
- **Salário pesa na base:** o quartil salarial mais baixo sai a **29,3%**, contra ~10% na metade superior. A renda mensal mediana de quem sai é 3.202 contra 5.204 de quem fica, e são mais jovens (idade mediana 32 vs. 36).

![Renda, tempo de empresa e idade por turnover](images/income_tenure_age_by_attrition.png)

- **Satisfação e participação protegem:** satisfação baixa (nível 1) sai a 22,8% contra 11,3% no nível 4; quem **não tem stock options** sai a 24,4% contra 9,4% com nível 1.
- Viagens frequentes a trabalho (24,9%) e estado civil solteiro (25,5%) correlacionam com maior saída — correlações para interpretar com cuidado, nunca alavancas de ação do RH (veja Limitações e ética).

## Abordagem de modelagem

- **Limpeza:** removidas colunas constantes/identificadoras (`EmployeeCount`, `EmployeeNumber`, `Over18`, `StandardHours`); sem valores faltantes nem duplicados.
- **Pipeline de pré-processamento** (ajustado só nos dados de treino, para evitar vazamento): imputação pela mediana + padronização para numéricas; imputação pela moda + one-hot encoding para categóricas.
- **Divisão:** treino/teste estratificada 80/20 (1.176 / 294 linhas; 47 saídas no teste), preservando os 16,1% de positivos.
- **Modelos comparados:** Regressão Logística (`class_weight="balanced"`), Random Forest (`class_weight="balanced_subsample"`, 400 árvores) e HistGradientBoosting. O balanceamento de classes força atenção à classe minoritária "sai" — acurácia seria inútil aqui (prever "ninguém sai" já acerta ~84%).
- **Avaliação:** validação cruzada estratificada de 5 folds (ROC-AUC) no treino; ROC-AUC, PR-AUC, recall, precisão, F1 e matriz de confusão no teste, com limiar 0,5.

## Resultados

| Modelo | ROC-AUC CV (treino) | ROC-AUC teste | PR-AUC | Recall | Precisão | F1 |
|---|---|---|---|---|---|---|
| **Regressão Logística** | **0,827 ± 0,028** | **0,803** | **0,561** | **0,638** | 0,349 | **0,451** |
| Random Forest | 0,807 ± 0,030 | 0,788 | 0,437 | 0,106 | 0,625 | 0,182 |
| HistGradientBoosting | 0,803 ± 0,029 | 0,775 | 0,492 | 0,213 | 0,714 | 0,328 |

![Curvas ROC](images/roc_curves.png)

A **Regressão Logística vence** no ranqueamento e, graças ao balanceamento, captura **63,8% das saídas reais** (30 de 47) no limiar 0,5, com 56 alarmes falsos entre 247 que ficaram. Os modelos de árvore ranqueiam bem, mas são conservadores no 0,5 (Random Forest sinaliza só 5 de 47). Para alerta precoce no RH, **recall importa mais** — perder um futuro desligamento custa muito mais que um alarme falso que gera uma conversa de retenção — então a regressão logística balanceada é a escolha prática, com o limiar ajustado à capacidade de ação do RH.

![Matriz de confusão](images/confusion_matrix.png)

## Principais fatores do turnover

![Importância das variáveis](images/feature_importance.png)

Importância do Random Forest e coeficientes da regressão concordam: **renda mensal, idade, anos totais de trabalho, tempo de empresa, hora extra, stock options, distância de casa e cargo** dominam. Na direção: cargos de técnico de laboratório/representante de vendas, viagens frequentes e hora extra puxam o risco para cima; cargos seniores de pesquisa, sem hora extra, mais experiência e maior satisfação puxam para baixo. (Alguns coeficientes numéricos invertem o sinal vs. EDA por colinearidade — interprete coeficientes individuais com cautela.)

## Recomendações para o RH

1. **Corrija a hora extra primeiro.** 30,5% de turnover entre quem faz hora extra é problema de carga/quadro antes de ser problema de previsão: limite hora extra sustentada e rebalanceie ou contrate em Vendas e Laboratório.
2. **Proteja os dois primeiros anos.** Com 34,9% de saída no ano um, invista em integração estruturada, mentor, check-ins de 30-60-90 dias e conversa precoce de plano de carreira.
3. **Revise as faixas salariais da base.** O quartil mais baixo (29,3%) — especialmente representantes de vendas (39,8%) — é mais barato ajustar ao mercado do que repor sem parar.
4. **Use instrumentos de retenção.** Mesmo pequenas concessões de stock options (24,4% → 9,4%) criam um motivo concreto para ficar.
5. **Aja nos sinais de satisfação.** Pesquisas de clima + acompanhamento do gestor transformam sinalizações do modelo em conversas de apoio sobre carga e desenvolvimento.
6. **Use o modelo como lista de alerta precoce, não como rótulo.** Quem for sinalizado deve receber apoio, nunca punição; retreine periodicamente e audite justiça das previsões.

## Como executar

```bash
git clone https://github.com/Fabiano0306/employee-attrition-prediction.git
cd employee-attrition-prediction
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Treina todos os modelos e imprime as métricas (baixa o dataset na 1ª execução)
python src/train.py

# Ou explore a análise completa
jupyter notebook notebooks/01_eda_and_modeling.ipynb
```

## Estrutura do repositório

```
employee-attrition-prediction/
├── README.md          # esta página (português)
├── README.en.md       # English version
├── requirements.txt
├── data/
│   └── SOURCE.md                  # origem do dataset (CSV baixado em execução)
├── notebooks/
│   └── 01_eda_and_modeling.ipynb  # EDA + modelagem, executado
├── src/
│   └── train.py                   # treino reproduzível + métricas
└── images/                        # gráficos usados neste README
```

## Limitações e ética

- Os dados são uma **amostra fictícia da IBM**; os resultados demonstram método, não uma força de trabalho real, e não devem ser citados como fatos do mercado de trabalho.
- **Não há dimensão temporal**: o modelo prevê "saiu em algum momento", não "sai nos próximos 6 meses", que é o que um sistema operacional de RH precisa.
- **Correlação não é causalidade.** Variáveis como estado civil ou idade nunca devem orientar decisões sobre indivíduos; um modelo em produção deve excluir atributos protegidos, ser auditado por justiça entre grupos e servir só para *oferecer apoio* (revisão de carga, desenvolvimento, equidade salarial) — nunca para ação punitiva ou discriminatória.
- Com 237 casos positivos, as métricas têm variância; usa-se validação cruzada e teste separado, mas diferenças pequenas entre modelos não devem ser superinterpretadas.

## Autor

**Fabiano Costa** — cientista de dados em formação (pós-graduando em Ciência de Dados & IA) com background em RH/gestão, em Taubaté/SP. Criador do [LembreiPaguei](https://lembretedecontas.com.br).

[LinkedIn](https://www.linkedin.com/in/fabiano-costa-dev) ·
[GitHub](https://github.com/Fabiano0306) ·
[Portfólio](https://fabianocostadev2026.netlify.app)
