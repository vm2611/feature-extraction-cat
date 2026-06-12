import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score, f1_score
from catboost import CatBoostClassifier
from tsfresh import extract_features, select_features
from tsfresh.feature_extraction import MinimalFCParameters
from tsfresh.utilities.dataframe_functions import impute

def main():
    # 1. Carregar dataset
    df = pd.read_csv('pd_speech_features.csv', header=1).copy()

    # 2. Preparar para o tsfresh
    df['time'] = df.groupby('id').cumcount()
    y_grouped = df.groupby('id')['class'].first()
    df_features_tsfresh = df.drop(columns=['class']).copy()

    print("Iniciando a Extração de Características com tsfresh...")

   #Cria as 7530 colunas, agrupando 1 linha por paciente
    X_extracted = extract_features(
        df_features_tsfresh, 
        column_id="id", 
        column_sort="time",
        default_fc_parameters=MinimalFCParameters()
    )

    print(f"\nExtração concluída! O modelo gerou {X_extracted.shape[1]} colunas.")
    
    # O tsfresh exige que não existam valores nulos/infinitos antes da seleção, 
    # então usamos a função impute() para limpar os dados.
    print("Limpando valores nulos matemáticos...")
    X_extracted = impute(X_extracted)

  
    print("Aplicando FEATURE SELECTION (Filtrando variáveis irrelevantes)...")
    
    # O select_features testa matematicamente coluna por coluna contra o 
  
    X_selected = select_features(X_extracted, y_grouped)
    
    print(f" Reduzimos de {X_extracted.shape[1]} para apenas {X_selected.shape[1]} crelevantes.")

    # 4. Dividir em dados de Treino e Teste
    # Aqui NÃO precisamos do voto majoritário (reshape), pois o X_selected já tem 1 linha = 1 paciente!
    X_train, X_test, y_train, y_test = train_test_split(
        X_selected.values, y_grouped.values, test_size=0.2, random_state=42
    )


    print("\nTreinando  CatBoost")
    clf = CatBoostClassifier(
        iterations=500,
        learning_rate=0.1, 
        depth=6, 
        verbose=100
    )
    clf.fit(X_train, y_train)


    y_pred = clf.predict(X_test)

    f1        = f1_score(y_test, y_pred)
    accuracy  = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall    = recall_score(y_test, y_pred)

    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

    print("\n" + "="*40)
    print("        MATRIZ DE CONFUSÃO                ")
    print("="*40)
    print(f"Verdadeiros Positivos (TP): {tp}")
    print(f"Verdadeiros Negativos (TN): {tn}")
    print(f"Falsos Positivos (FP):      {fp}")
    print(f"Falsos Negativos (FN):      {fn}")
    print("-" * 40)
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 Score:  {f1:.4f}")

if __name__ == '__main__':
    main()