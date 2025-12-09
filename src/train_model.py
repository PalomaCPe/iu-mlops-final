"""
Script de treinamento do modelo de análise de sentimentos.

Este módulo implementa o treinamento de modelos de machine learning para
classificação de sentimentos, incluindo:
- Vetorização de texto (TF-IDF)
- Treinamento de múltiplos modelos
- Validação cruzada
- Seleção do melhor modelo
- Salvamento de modelos e vetorizadores
"""

import pandas as pd
import numpy as np
import os
import sys
import time
import logging
from typing import Dict, Any, Tuple
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.model_selection import cross_val_score
from sklearn.metrics import classification_report, accuracy_score
import warnings
warnings.filterwarnings('ignore')

# Adicionar diretório raiz ao path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils import (
    setup_logging, load_config, save_model,
    print_section, format_time, ensure_dir
)


class SentimentModelTrainer:
    """Classe para treinamento de modelos de análise de sentimentos."""
    
    def __init__(self, config_path: str = 'config/config.yaml'):
        """
        Inicializa o treinador de modelos.
        
        Args:
            config_path: Caminho para arquivo de configuração
        """
        self.logger = setup_logging()
        self.config = load_config(config_path)
        self.model_config = self.config.get('model', {})
        self.vectorizer = None
        self.best_model = None
        self.best_model_name = None
        
    def load_training_data(self, data_path: str = 'data/processed/train.csv') -> Tuple[pd.Series, pd.Series]:
        """
        Carrega dados de treinamento.
        
        Args:
            data_path: Caminho do arquivo de treino
        
        Returns:
            Tupla (X_train, y_train)
        """
        self.logger.info(f"Carregando dados de treino de: {data_path}")
        
        df = pd.read_csv(data_path)
        self.logger.info(f"Dados carregados: {len(df)} registros")
        
        X_train = df['cleaned_text']
        y_train = df['sentiment']
        
        # Estatísticas
        self.logger.info(f"Distribuição de classes:")
        self.logger.info(f"  Positivo: {(y_train == 1).sum()} ({(y_train == 1).sum()/len(y_train)*100:.1f}%)")
        self.logger.info(f"  Negativo: {(y_train == 0).sum()} ({(y_train == 0).sum()/len(y_train)*100:.1f}%)")
        
        return X_train, y_train
    
    def create_vectorizer(self) -> TfidfVectorizer:
        """
        Cria vetorizador TF-IDF.
        
        Returns:
            TfidfVectorizer configurado
        """
        self.logger.info("Criando vetorizador TF-IDF...")
        
        vectorizer_params = self.model_config.get('vectorizer', {})
        
        vectorizer = TfidfVectorizer(
            max_features=vectorizer_params.get('max_features', 5000),
            min_df=vectorizer_params.get('min_df', 5),
            max_df=vectorizer_params.get('max_df', 0.8),
            ngram_range=tuple(vectorizer_params.get('ngram_range', [1, 2])),
            stop_words='english'
        )
        
        self.logger.info(f"Vetorizador configurado:")
        self.logger.info(f"  max_features: {vectorizer.max_features}")
        self.logger.info(f"  ngram_range: {vectorizer.ngram_range}")
        
        return vectorizer
    
    def vectorize_text(self, X_train: pd.Series) -> np.ndarray:
        """
        Vetoriza texto usando TF-IDF.
        
        Args:
            X_train: Textos de treinamento
        
        Returns:
            Matriz TF-IDF
        """
        self.logger.info("Vetorizando textos...")
        
        if self.vectorizer is None:
            self.vectorizer = self.create_vectorizer()
        
        X_train_vec = self.vectorizer.fit_transform(X_train)
        
        self.logger.info(f"Matriz TF-IDF criada: {X_train_vec.shape}")
        self.logger.info(f"  Documentos: {X_train_vec.shape[0]}")
        self.logger.info(f"  Features: {X_train_vec.shape[1]}")
        
        return X_train_vec
    
    def get_models(self) -> Dict[str, Any]:
        """
        Define modelos para treinamento.
        
        Returns:
            Dicionário com modelos
        """
        models = {
            'Logistic Regression': LogisticRegression(
                max_iter=1000,
                random_state=self.config.get('random_state', 42),
                n_jobs=-1
            ),
            'Naive Bayes': MultinomialNB(),
            'Linear SVC': LinearSVC(
                max_iter=1000,
                random_state=self.config.get('random_state', 42)
            ),
            'Random Forest': RandomForestClassifier(
                n_estimators=100,
                random_state=self.config.get('random_state', 42),
                n_jobs=-1
            )
        }
        
        return models
    
    def train_and_evaluate_models(self, X_train_vec: np.ndarray, 
                                   y_train: pd.Series) -> Dict[str, Dict[str, float]]:
        """
        Treina e avalia múltiplos modelos com validação cruzada.
        
        Args:
            X_train_vec: Matriz de features
            y_train: Labels
        
        Returns:
            Dicionário com resultados de cada modelo
        """
        print_section("Treinamento e Avaliação de Modelos", char='-')
        
        models = self.get_models()
        results = {}
        cv_folds = self.model_config.get('cv_folds', 5)
        
        for model_name, model in models.items():
            self.logger.info(f"\nTreinando {model_name}...")
            
            try:
                # Validação cruzada
                start_time = time.time()
                cv_scores = cross_val_score(
                    model, X_train_vec, y_train, 
                    cv=cv_folds, 
                    scoring='accuracy',
                    n_jobs=-1
                )
                training_time = time.time() - start_time
                
                # Treinar modelo completo
                model.fit(X_train_vec, y_train)
                
                # Armazenar resultados
                results[model_name] = {
                    'model': model,
                    'cv_mean': cv_scores.mean(),
                    'cv_std': cv_scores.std(),
                    'training_time': training_time
                }
                
                self.logger.info(f"  Acurácia CV: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
                self.logger.info(f"  Tempo de treino: {format_time(training_time)}")
                
            except Exception as e:
                self.logger.error(f"  Erro ao treinar {model_name}: {str(e)}")
                continue
        
        return results
    
    def select_best_model(self, results: Dict[str, Dict[str, float]]) -> Tuple[Any, str]:
        """
        Seleciona o melhor modelo baseado em acurácia CV.
        
        Args:
            results: Resultados dos modelos
        
        Returns:
            Tupla (melhor_modelo, nome_modelo)
        """
        print_section("Seleção do Melhor Modelo", char='-')
        
        # Encontrar melhor modelo
        best_model_name = max(results, key=lambda x: results[x]['cv_mean'])
        best_model = results[best_model_name]['model']
        best_score = results[best_model_name]['cv_mean']
        
        self.logger.info(f"Melhor modelo: {best_model_name}")
        self.logger.info(f"Acurácia CV: {best_score:.4f}")
        
        # Exibir ranking
        print("\nRanking de Modelos:")
        print("=" * 70)
        sorted_results = sorted(results.items(), key=lambda x: x[1]['cv_mean'], reverse=True)
        
        for i, (name, metrics) in enumerate(sorted_results, 1):
            print(f"{i}. {name:25} - Acurácia: {metrics['cv_mean']:.4f} (+/- {metrics['cv_std']:.4f})")
        
        return best_model, best_model_name
    
    def save_artifacts(self, model: Any, model_name: str,
                      output_dir: str = 'models') -> None:
        """
        Salva modelo e vetorizador.
        
        Args:
            model: Modelo treinado
            model_name: Nome do modelo
            output_dir: Diretório de saída
        """
        ensure_dir(output_dir)
        
        # Salvar modelo
        model_path = os.path.join(output_dir, 'sentiment_model.pkl')
        save_model(model, model_path)
        
        # Salvar vetorizador
        vectorizer_path = os.path.join(output_dir, 'vectorizer.pkl')
        save_model(self.vectorizer, vectorizer_path)
        
        # Salvar metadados
        metadata = {
            'model_name': model_name,
            'vectorizer_features': self.vectorizer.max_features,
            'vocabulary_size': len(self.vectorizer.vocabulary_)
        }
        
        import json
        metadata_path = os.path.join(output_dir, 'model_metadata.json')
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=4)
        
        self.logger.info(f"Artefatos salvos em: {output_dir}")
    
    def run_training_pipeline(self, train_data_path: str = 'data/processed/train.csv',
                             output_dir: str = 'models') -> None:
        """
        Executa pipeline completo de treinamento.
        
        Args:
            train_data_path: Caminho dos dados de treino
            output_dir: Diretório de saída
        """
        start_time = time.time()
        print_section("TREINAMENTO DO MODELO - ANÁLISE DE SENTIMENTOS")
        
        try:
            # 1. Carregar dados
            print_section("1. Carregamento de Dados", char='-')
            X_train, y_train = self.load_training_data(train_data_path)
            
            # 2. Vetorizar texto
            print_section("2. Vetorização de Texto", char='-')
            X_train_vec = self.vectorize_text(X_train)
            
            # 3. Treinar modelos
            print_section("3. Treinamento de Modelos", char='-')
            results = self.train_and_evaluate_models(X_train_vec, y_train)
            
            # 4. Selecionar melhor modelo
            best_model, best_model_name = self.select_best_model(results)
            self.best_model = best_model
            self.best_model_name = best_model_name
            
            # 5. Salvar artefatos
            print_section("5. Salvamento de Artefatos", char='-')
            self.save_artifacts(best_model, best_model_name, output_dir)
            
            # Resumo final
            elapsed_time = time.time() - start_time
            print_section("TREINAMENTO CONCLUÍDO COM SUCESSO!", char='=')
            print(f"Tempo total: {format_time(elapsed_time)}")
            print(f"Melhor modelo: {best_model_name}")
            print(f"Modelos salvos em: {output_dir}")
            
        except Exception as e:
            self.logger.error(f"Erro no pipeline de treinamento: {str(e)}")
            raise


def main():
    """Função principal para execução standalone."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Treinamento de modelo de análise de sentimentos')
    parser.add_argument('--train-data', type=str, default='data/processed/train.csv',
                       help='Caminho dos dados de treino')
    parser.add_argument('--output', type=str, default='models',
                       help='Diretório de saída para modelos')
    parser.add_argument('--config', type=str, default='config/config.yaml',
                       help='Arquivo de configuração')
    
    args = parser.parse_args()
    
    # Executar pipeline
    trainer = SentimentModelTrainer(config_path=args.config)
    trainer.run_training_pipeline(
        train_data_path=args.train_data,
        output_dir=args.output
    )


if __name__ == "__main__":
    main()
