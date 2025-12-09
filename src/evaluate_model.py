"""
Script de avaliação do modelo de análise de sentimentos.

Este módulo implementa a avaliação completa do modelo treinado, incluindo:
- Métricas de classificação (acurácia, precisão, recall, F1-score)
- Matriz de confusão
- Curva ROC e AUC
- Relatório detalhado de classificação
- Visualizações de desempenho
"""

import pandas as pd
import numpy as np
import os
import sys
import time
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, Any, Tuple
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, auc,
    roc_auc_score
)
import warnings
warnings.filterwarnings('ignore')

# Adicionar diretório raiz ao path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils import (
    setup_logging, load_config, load_model, save_metrics,
    print_section, format_time, ensure_dir
)


class ModelEvaluator:
    """Classe para avaliação de modelos de análise de sentimentos."""
    
    def __init__(self, config_path: str = 'config/config.yaml'):
        """
        Inicializa o avaliador de modelos.
        
        Args:
            config_path: Caminho para arquivo de configuração
        """
        self.logger = setup_logging()
        self.config = load_config(config_path)
        self.model = None
        self.vectorizer = None
        
    def load_artifacts(self, model_dir: str = 'models') -> None:
        """
        Carrega modelo e vetorizador.
        
        Args:
            model_dir: Diretório dos modelos
        """
        self.logger.info("Carregando artefatos do modelo...")
        
        model_path = os.path.join(model_dir, 'sentiment_model.pkl')
        vectorizer_path = os.path.join(model_dir, 'vectorizer.pkl')
        
        self.model = load_model(model_path)
        self.vectorizer = load_model(vectorizer_path)
        
        self.logger.info("Artefatos carregados com sucesso")
    
    def load_test_data(self, test_path: str = 'data/processed/test.csv') -> Tuple[pd.Series, pd.Series]:
        """
        Carrega dados de teste.
        
        Args:
            test_path: Caminho dos dados de teste
        
        Returns:
            Tupla (X_test, y_test)
        """
        self.logger.info(f"Carregando dados de teste de: {test_path}")
        
        df = pd.read_csv(test_path)
        self.logger.info(f"Dados carregados: {len(df)} registros")
        
        X_test = df['cleaned_text']
        y_test = df['sentiment']
        
        return X_test, y_test
    
    def predict(self, X_test: pd.Series) -> Tuple[np.ndarray, np.ndarray]:
        """
        Faz predições no conjunto de teste.
        
        Args:
            X_test: Textos de teste
        
        Returns:
            Tupla (predições, probabilidades)
        """
        self.logger.info("Fazendo predições...")
        
        # Vetorizar texto
        X_test_vec = self.vectorizer.transform(X_test)
        
        # Predições
        y_pred = self.model.predict(X_test_vec)
        
        # Probabilidades (se disponível)
        if hasattr(self.model, 'predict_proba'):
            y_proba = self.model.predict_proba(X_test_vec)[:, 1]
        elif hasattr(self.model, 'decision_function'):
            y_proba = self.model.decision_function(X_test_vec)
        else:
            y_proba = None
        
        self.logger.info(f"Predições realizadas: {len(y_pred)} registros")
        
        return y_pred, y_proba
    
    def calculate_metrics(self, y_test: np.ndarray, y_pred: np.ndarray,
                         y_proba: np.ndarray = None) -> Dict[str, float]:
        """
        Calcula métricas de avaliação.
        
        Args:
            y_test: Labels verdadeiros
            y_pred: Predições
            y_proba: Probabilidades (opcional)
        
        Returns:
            Dicionário com métricas
        """
        self.logger.info("Calculando métricas...")
        
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, average='binary'),
            'recall': recall_score(y_test, y_pred, average='binary'),
            'f1_score': f1_score(y_test, y_pred, average='binary'),
            'precision_macro': precision_score(y_test, y_pred, average='macro'),
            'recall_macro': recall_score(y_test, y_pred, average='macro'),
            'f1_score_macro': f1_score(y_test, y_pred, average='macro')
        }
        
        # AUC-ROC se probabilidades disponíveis
        if y_proba is not None:
            try:
                metrics['roc_auc'] = roc_auc_score(y_test, y_proba)
            except Exception as e:
                self.logger.warning(f"Não foi possível calcular ROC-AUC: {str(e)}")
        
        return metrics
    
    def print_metrics(self, metrics: Dict[str, float]) -> None:
        """
        Imprime métricas formatadas.
        
        Args:
            metrics: Dicionário com métricas
        """
        print_section("Métricas de Desempenho", char='-')
        
        print("\nMétricas Binárias:")
        print(f"  Acurácia:    {metrics['accuracy']:.4f}")
        print(f"  Precisão:    {metrics['precision']:.4f}")
        print(f"  Recall:      {metrics['recall']:.4f}")
        print(f"  F1-Score:    {metrics['f1_score']:.4f}")
        
        if 'roc_auc' in metrics:
            print(f"  ROC-AUC:     {metrics['roc_auc']:.4f}")
        
        print("\nMétricas Macro (média das classes):")
        print(f"  Precisão:    {metrics['precision_macro']:.4f}")
        print(f"  Recall:      {metrics['recall_macro']:.4f}")
        print(f"  F1-Score:    {metrics['f1_score_macro']:.4f}")
    
    def plot_confusion_matrix(self, y_test: np.ndarray, y_pred: np.ndarray,
                             output_path: str = 'reports/confusion_matrix.png') -> None:
        """
        Plota e salva matriz de confusão.
        
        Args:
            y_test: Labels verdadeiros
            y_pred: Predições
            output_path: Caminho para salvar figura
        """
        self.logger.info("Gerando matriz de confusão...")
        
        # Calcular matriz
        cm = confusion_matrix(y_test, y_pred)
        
        # Criar figura
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['Negativo', 'Positivo'],
                   yticklabels=['Negativo', 'Positivo'])
        plt.title('Matriz de Confusão', fontsize=14, fontweight='bold')
        plt.ylabel('Valor Real', fontsize=12)
        plt.xlabel('Valor Predito', fontsize=12)
        
        # Salvar
        ensure_dir(os.path.dirname(output_path))
        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        self.logger.info(f"Matriz de confusão salva em: {output_path}")
        
        # Imprimir matriz no console
        print("\nMatriz de Confusão:")
        print("                 Predito")
        print("                 Neg  Pos")
        print(f"Real  Negativo  {cm[0][0]:4d} {cm[0][1]:4d}")
        print(f"      Positivo  {cm[1][0]:4d} {cm[1][1]:4d}")
    
    def plot_roc_curve(self, y_test: np.ndarray, y_proba: np.ndarray,
                      output_path: str = 'reports/roc_curve.png') -> None:
        """
        Plota e salva curva ROC.
        
        Args:
            y_test: Labels verdadeiros
            y_proba: Probabilidades
            output_path: Caminho para salvar figura
        """
        if y_proba is None:
            self.logger.warning("Probabilidades não disponíveis. Curva ROC não será gerada.")
            return
        
        self.logger.info("Gerando curva ROC...")
        
        # Calcular curva ROC
        fpr, tpr, thresholds = roc_curve(y_test, y_proba)
        roc_auc = auc(fpr, tpr)
        
        # Criar figura
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2, 
                label=f'Curva ROC (AUC = {roc_auc:.4f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', 
                label='Aleatório (AUC = 0.5000)')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('Taxa de Falsos Positivos', fontsize=12)
        plt.ylabel('Taxa de Verdadeiros Positivos', fontsize=12)
        plt.title('Curva ROC (Receiver Operating Characteristic)', fontsize=14, fontweight='bold')
        plt.legend(loc="lower right")
        plt.grid(alpha=0.3)
        
        # Salvar
        ensure_dir(os.path.dirname(output_path))
        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        self.logger.info(f"Curva ROC salva em: {output_path}")
    
    def generate_classification_report(self, y_test: np.ndarray, y_pred: np.ndarray,
                                      output_path: str = 'reports/classification_report.txt') -> None:
        """
        Gera e salva relatório de classificação detalhado.
        
        Args:
            y_test: Labels verdadeiros
            y_pred: Predições
            output_path: Caminho para salvar relatório
        """
        self.logger.info("Gerando relatório de classificação...")
        
        # Gerar relatório
        report = classification_report(y_test, y_pred, 
                                      target_names=['Negativo', 'Positivo'],
                                      digits=4)
        
        # Imprimir no console
        print("\nRelatório de Classificação:")
        print("=" * 70)
        print(report)
        
        # Salvar em arquivo
        ensure_dir(os.path.dirname(output_path))
        with open(output_path, 'w') as f:
            f.write("Relatório de Classificação - Análise de Sentimentos\n")
            f.write("=" * 70 + "\n\n")
            f.write(report)
        
        self.logger.info(f"Relatório salvo em: {output_path}")
    
    def plot_performance_summary(self, metrics: Dict[str, float],
                                output_path: str = 'reports/performance_summary.png') -> None:
        """
        Plota resumo visual das métricas.
        
        Args:
            metrics: Dicionário com métricas
            output_path: Caminho para salvar figura
        """
        self.logger.info("Gerando resumo visual de desempenho...")
        
        # Preparar dados
        metric_names = ['Acurácia', 'Precisão', 'Recall', 'F1-Score']
        metric_values = [
            metrics['accuracy'],
            metrics['precision'],
            metrics['recall'],
            metrics['f1_score']
        ]
        
        # Criar figura
        fig, ax = plt.subplots(figsize=(10, 6))
        
        bars = ax.barh(metric_names, metric_values, color=['#2ecc71', '#3498db', '#e74c3c', '#f39c12'])
        
        # Adicionar valores nas barras
        for i, (bar, value) in enumerate(zip(bars, metric_values)):
            ax.text(value + 0.01, i, f'{value:.4f}', 
                   va='center', fontweight='bold')
        
        ax.set_xlim([0, 1.1])
        ax.set_xlabel('Valor da Métrica', fontsize=12)
        ax.set_title('Resumo de Desempenho do Modelo', fontsize=14, fontweight='bold')
        ax.grid(axis='x', alpha=0.3)
        
        # Salvar
        ensure_dir(os.path.dirname(output_path))
        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        self.logger.info(f"Resumo visual salvo em: {output_path}")
    
    def run_evaluation_pipeline(self, test_data_path: str = 'data/processed/test.csv',
                               model_dir: str = 'models',
                               output_dir: str = 'reports') -> Dict[str, float]:
        """
        Executa pipeline completo de avaliação.
        
        Args:
            test_data_path: Caminho dos dados de teste
            model_dir: Diretório dos modelos
            output_dir: Diretório de saída para relatórios
        
        Returns:
            Dicionário com métricas
        """
        start_time = time.time()
        print_section("AVALIAÇÃO DO MODELO - ANÁLISE DE SENTIMENTOS")
        
        try:
            # 1. Carregar artefatos
            print_section("1. Carregamento de Artefatos", char='-')
            self.load_artifacts(model_dir)
            
            # 2. Carregar dados de teste
            print_section("2. Carregamento de Dados de Teste", char='-')
            X_test, y_test = self.load_test_data(test_data_path)
            
            # 3. Fazer predições
            print_section("3. Predições", char='-')
            y_pred, y_proba = self.predict(X_test)
            
            # 4. Calcular métricas
            print_section("4. Cálculo de Métricas", char='-')
            metrics = self.calculate_metrics(y_test, y_pred, y_proba)
            self.print_metrics(metrics)
            
            # 5. Gerar visualizações
            print_section("5. Geração de Visualizações", char='-')
            
            # Matriz de confusão
            self.plot_confusion_matrix(y_test, y_pred, 
                                      os.path.join(output_dir, 'confusion_matrix.png'))
            
            # Curva ROC
            if y_proba is not None:
                self.plot_roc_curve(y_test, y_proba,
                                   os.path.join(output_dir, 'roc_curve.png'))
            
            # Resumo de desempenho
            self.plot_performance_summary(metrics,
                                         os.path.join(output_dir, 'performance_summary.png'))
            
            # 6. Gerar relatórios
            print_section("6. Geração de Relatórios", char='-')
            self.generate_classification_report(y_test, y_pred,
                                               os.path.join(output_dir, 'classification_report.txt'))
            
            # Salvar métricas em JSON
            metrics_path = os.path.join(output_dir, 'metrics.json')
            save_metrics(metrics, metrics_path)
            
            # Resumo final
            elapsed_time = time.time() - start_time
            print_section("AVALIAÇÃO CONCLUÍDA COM SUCESSO!", char='=')
            print(f"Tempo total: {format_time(elapsed_time)}")
            print(f"Acurácia: {metrics['accuracy']:.4f}")
            print(f"F1-Score: {metrics['f1_score']:.4f}")
            print(f"Relatórios salvos em: {output_dir}")
            
            return metrics
            
        except Exception as e:
            self.logger.error(f"Erro no pipeline de avaliação: {str(e)}")
            raise


def main():
    """Função principal para execução standalone."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Avaliação de modelo de análise de sentimentos')
    parser.add_argument('--test-data', type=str, default='data/processed/test.csv',
                       help='Caminho dos dados de teste')
    parser.add_argument('--model-dir', type=str, default='models',
                       help='Diretório dos modelos')
    parser.add_argument('--output', type=str, default='reports',
                       help='Diretório de saída para relatórios')
    parser.add_argument('--config', type=str, default='config/config.yaml',
                       help='Arquivo de configuração')
    
    args = parser.parse_args()
    
    # Executar pipeline
    evaluator = ModelEvaluator(config_path=args.config)
    evaluator.run_evaluation_pipeline(
        test_data_path=args.test_data,
        model_dir=args.model_dir,
        output_dir=args.output
    )


if __name__ == "__main__":
    main()
