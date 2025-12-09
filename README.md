# Projeto Final - Análise de Sentimentos em Avaliações de E-commerce

## 📋 Descrição do Projeto

Este projeto implementa um **pipeline de MLOps Nível 0** para análise de sentimentos em avaliações de produtos da Amazon. O objetivo é classificar automaticamente avaliações como positivas ou negativas, proporcionando insights valiosos para otimização da experiência de compra e estratégias de marketing.

### Contexto do Desafio

Em um mercado cada vez mais competitivo, a satisfação do cliente é um dos principais indicadores de sucesso para um e-commerce. Este projeto permite entender como os clientes percebem os produtos e serviços oferecidos através da análise automatizada de avaliações.

## 🎯 Objetivos

- Implementar um pipeline completo de MLOps Nível 0
- Classificar sentimentos em avaliações de produtos (positivo/negativo)
- Processar e analisar dados em escala
- Fornecer métricas de desempenho do modelo
- Documentar todo o processo de seleção e tratamento de dados

## 📊 Dados

**Fonte:** [Amazon Reviews Dataset - Kaggle](https://www.kaggle.com/datasets/kritanjalijain/amazon-reviews/data)

### Estratégia de Seleção dos Dados

Dado o tamanho significativo do dataset, foi implementada uma estratégia de seleção criteriosa:

1. **Amostragem Estratificada**: Garantir representatividade de ambas as classes (positivo/negativo)
2. **Balanceamento**: Equilibrar as classes para evitar viés no modelo
3. **Qualidade**: Filtrar avaliações com texto suficiente para análise
4. **Tamanho**: Utilizar subset que permita treinamento eficiente mantendo qualidade

Os detalhes específicos da seleção estão documentados nos notebooks e scripts de preparação de dados.

## 🏗️ Estrutura do Projeto

```
projeto-final/
├── README.md                 # Documentação do projeto
├── requirements.txt          # Dependências Python
├── config/
│   └── config.yaml          # Configurações do pipeline
├── data/
│   ├── raw/                 # Dados brutos (não versionados)
│   └── processed/           # Dados processados
├── notebooks/
│   └── 01_exploratory_analysis.ipynb  # Análise exploratória
├── src/
│   ├── __init__.py
│   ├── data_preparation.py  # Preparação e seleção de dados
│   ├── train_model.py       # Treinamento do modelo
│   ├── evaluate_model.py    # Avaliação do modelo
│   ├── inference.py         # Predições
│   └── utils.py             # Funções auxiliares
├── models/                  # Modelos treinados salvos
├── reports/                 # Relatórios e métricas
└── pipeline.py              # Pipeline principal MLOps Nível 0
```

## 🚀 Como Usar

### 1. Instalação

```bash
# Clone o repositório e navegue até o diretório
cd projeto-final

# Crie um ambiente virtual (opcional mas recomendado)
python -m venv venv
source venv/bin/activate  # No Windows: venv\Scripts\activate

# Instale as dependências
pip install -r requirements.txt
```

### 2. Download dos Dados

Baixe o dataset do Kaggle:
- Acesse: https://www.kaggle.com/datasets/kritanjalijain/amazon-reviews/data
- Faça o download e coloque o arquivo CSV em `data/raw/`

### 3. Executar o Pipeline Completo

```bash
# Execute o pipeline de ponta a ponta
python pipeline.py
```

### 4. Executar Etapas Individuais

```bash
# Preparação de dados
python src/data_preparation.py

# Treinamento
python src/train_model.py

# Avaliação
python src/evaluate_model.py

# Inferência
python src/inference.py --text "This product is amazing!"
```

### 5. Análise Exploratória

Abra o notebook Jupyter para análise detalhada:

```bash
jupyter notebook notebooks/01_exploratory_analysis.ipynb
```

## 🔧 Configuração

Edite o arquivo `config/config.yaml` para ajustar parâmetros do pipeline:

- Tamanho da amostra de dados
- Proporção de dados de treino/teste
- Hiperparâmetros do modelo
- Caminhos de arquivos

## 📈 Métricas e Avaliação

O pipeline gera automaticamente:

- **Métricas de desempenho**: Acurácia, Precisão, Recall, F1-Score
- **Matriz de confusão**: Visualização dos erros de classificação
- **Relatório de classificação**: Detalhamento por classe
- **Curva ROC**: Análise do trade-off entre sensibilidade e especificidade

Os relatórios são salvos em `reports/`.

## 🛠️ Tecnologias Utilizadas

- **Python 3.8+**
- **Pandas & NumPy**: Manipulação de dados
- **Scikit-learn**: Machine Learning
- **NLTK/spaCy**: Processamento de linguagem natural
- **Matplotlib/Seaborn**: Visualizações
- **Jupyter**: Análise exploratória
- **PyYAML**: Gerenciamento de configurações

## 📝 Pipeline MLOps Nível 0

Este é um pipeline **Nível 0** que inclui:

1. ✅ Processo manual mas documentado
2. ✅ Scripts modulares e reutilizáveis
3. ✅ Configuração centralizada
4. ✅ Versionamento de código
5. ✅ Métricas e avaliação sistemática
6. ✅ Documentação completa

**Próximos passos para níveis superiores:**
- Automação com CI/CD
- Versionamento de dados (DVC)
- Monitoramento de modelo
- Re-treinamento automático
- Deploy em produção

## 👥 Autor

Projeto Final - Tutoria ML

## 📄 Licença

Este projeto é para fins educacionais.

## 🤝 Contribuições

Sugestões e melhorias são bem-vindas! Abra uma issue ou pull request.

---

**Data de Criação**: Dezembro 2025
