import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Dict, Tuple

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.utils.multiclass import unique_labels

# --- Constantes ---
# Para evitar "magic strings" e "magic numbers" espalhados pelo código.
FILE_PATH = "glicose_data.csv"
COLUMNS_TO_DROP = ["Unnamed: 20", "Unnamed: 21"]
FEATURE_COLUMNS = ["SONO", "KCAL", "CARB", "padel"]
TARGET_COLUMN = "GLICEMIA"
COLUMNS_TO_CLEAN = ["KCAL", "CARB", "GLICEMIA"]

# Mapeamentos para conversão de categorias
KCAL_CARB_MAP = {"Abaixo": 0, "Recomendado": 1, "Acima": 2}
GLICEMIA_MAP = {"Abaixo": 0, "Ideal": 1, "Acima": 2}
TARGET_NAMES = ["Abaixo", "Ideal", "Acima"]

# Parâmetros do Modelo e Divisão de Dados
TEST_SIZE = 0.2
RANDOM_STATE = 42
MAX_ITERATIONS = 2000


def load_and_clean_initial_data(file_path: str, columns_to_drop: List[str]) -> pd.DataFrame:
    """
    Carrega os dados de um arquivo CSV e remove colunas desnecessárias.

    Args:
        file_path (str): O caminho para o arquivo CSV.
        columns_to_drop (List[str]): Lista de colunas a serem removidas.

    Returns:
        pd.DataFrame: O DataFrame carregado e com colunas removidas.
    """
    try:
        df = pd.read_csv(file_path)
        df = df.drop(columns=columns_to_drop, errors="ignore")
        return df
    except FileNotFoundError:
        print(f"Erro: O arquivo '{file_path}' não foi encontrado.")
        return pd.DataFrame()


def preprocess_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Realiza todo o pré-processamento nos dados, incluindo limpeza, mapeamento e separação.

    Args:
        df (pd.DataFrame): O DataFrame bruto.

    Returns:
        Tuple[pd.DataFrame, pd.Series]: Uma tupla contendo as features (X) e o alvo (y).
    """
    # 1. Seleciona colunas de interesse e remove linhas com valores nulos
    cols_to_use = FEATURE_COLUMNS + [TARGET_COLUMN]
    processed_df = df[cols_to_use].copy().dropna()

    # 2. Limpa e padroniza as colunas de texto
    for col in COLUMNS_TO_CLEAN:
        if processed_df[col].dtype == 'object':
            processed_df[col] = processed_df[col].str.strip().str.capitalize()

    # 3. Mapeia as categorias para valores numéricos
    processed_df["KCAL"] = processed_df["KCAL"].map(KCAL_CARB_MAP)
    processed_df["CARB"] = processed_df["CARB"].map(KCAL_CARB_MAP)
    processed_df[TARGET_COLUMN] = processed_df[TARGET_COLUMN].map(GLICEMIA_MAP)

    # 4. Remove linhas que possam ter ficado com NaN após o mapeamento
    processed_df = processed_df.dropna()

    # 5. Separa features (X) e alvo (y) com os tipos corretos
    X = processed_df[FEATURE_COLUMNS].astype(float)
    y = processed_df[TARGET_COLUMN].astype(int)

    return X, y


def train_logistic_regression(X_train: pd.DataFrame, y_train: pd.Series) -> LogisticRegression:
    """
    Treina um modelo de Regressão Logística.

    Args:
        X_train (pd.DataFrame): Features de treinamento.
        y_train (pd.Series): Alvo de treinamento.

    Returns:
        LogisticRegression: O modelo treinado.
    """
    model = LogisticRegression(
        multi_class='multinomial',
        solver='lbfgs',
        max_iter=MAX_ITERATIONS
    )
    model.fit(X_train, y_train)
    print("Modelo treinado com sucesso.")
    return model


def evaluate_model(model: LogisticRegression, X_test: pd.DataFrame, y_test: pd.Series):
    """
    Avalia o modelo e imprime a acurácia e o relatório de classificação.

    Args:
        model (LogisticRegression): O modelo treinado.
        X_test (pd.DataFrame): Features de teste.
        y_test (pd.Series): Alvo de teste.
    """
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    # Garante que os rótulos e nomes estejam na ordem correta
    labels_present = np.sort(unique_labels(y_test, y_pred))
    target_names_present = [TARGET_NAMES[i] for i in labels_present]

    print(f"\nAcurácia: {accuracy:.4f}\n")
    print("Relatório de Classificação:\n")
    print(classification_report(
        y_test,
        y_pred,
        labels=labels_present,
        target_names=target_names_present,
        zero_division=0
    ))


def plot_confusion_matrix_custom(y_test: pd.Series, y_pred: np.ndarray, class_names: List[str]):
    """
    Plota uma matriz de confusão customizada e mais legível.

    Args:
        y_test (pd.Series): Valores reais.
        y_pred (np.ndarray): Valores previstos pelo modelo.
        class_names (List[str]): Nomes das classes para os eixos.
    """
    labels_present = np.sort(unique_labels(y_test, y_pred))
    cm = confusion_matrix(y_test, y_pred, labels=labels_present)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.title("Matriz de Confusão", fontsize=16)
    plt.ylabel("Real", fontsize=12)
    plt.xlabel("Previsto", fontsize=12)
    plt.show()


def plot_feature_distribution(data: pd.Series, title: str, xlabel: str):
    """
    Plota um histograma para a distribuição de uma feature.

    Args:
        data (pd.Series): A série de dados da feature.
        title (str): Título do gráfico.
        xlabel (str): Rótulo do eixo X.
    """
    plt.figure(figsize=(10, 6))
    sns.histplot(data.astype(float), bins=20, kde=True)
    plt.title(title, fontsize=16)
    plt.xlabel(xlabel, fontsize=12)
    plt.ylabel("Frequência", fontsize=12)
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.show()


def main():
    """
    Função principal que orquestra a execução do script.
    """
    # 1. Carga e Limpeza
    df_raw = load_and_clean_initial_data(FILE_PATH, COLUMNS_TO_DROP)
    if df_raw.empty:
        return

    # 2. Pré-processamento
    X, y = preprocess_features(df_raw)

    # 3. Divisão em Treino e Teste
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    # 4. Treinamento do Modelo
    model = train_logistic_regression(X_train, y_train)

    # 5. Avaliação
    evaluate_model(model, X_test, y_test)

    # 6. Visualização dos Resultados
    y_pred = model.predict(X_test)
    plot_confusion_matrix_custom(y_test, y_pred, class_names=TARGET_NAMES)
    plot_feature_distribution(
        X['padel'],
        title="Distribuição do Nível de Esforço (padel)",
        xlabel="Nível de Esforço (padel)"
    )


if __name__ == "__main__":
    main()