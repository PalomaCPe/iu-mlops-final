#!/usr/bin/env python3
"""
Pipeline Principal - MLOps Nível 0
Análise de Sentimentos em Avaliações de E-commerce

Este script orquestra todo o pipeline de MLOps, executando as seguintes etapas:
1. Preparação de dados
2. Treinamento do modelo
3. Avaliação do modelo

Uso:
    python pipeline.py                    # Executar pipeline completo
    python pipeline.py --skip-data        # Pular preparação de dados
    python pipeline.py --skip-training    # Pular treinamento
    python pipeline.py --skip-evaluation  # Pular avaliação
"""

import os
import sys
import time
import argparse
from typing import List
import warnings
warnings.filterwarnings('ignore')

# Adicionar diretório src ao path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.utils import setup_logging, load_config, print_section, format_time
from src.data_preparation import DataPreparation
from src.train_model import SentimentModelTrainer
from src.evaluate_model import ModelEvaluator


class MLOpsPipeline:
    """Classe principal do pipeline MLOps Nível 0."""
    
    def __init__(self, config_path: str = 'config/config.yaml'):
        """
        Inicializa o pipeline.
        
        Args:
            config_path: Caminho para arquivo de configuração
        """
        self.logger = setup_logging()
        self.config = load_config(config_path)
        self.config_path = config_path
        
        # Status das etapas
        self.steps_completed = {
            'data_preparation': False,
            'model_training': False,
            'model_evaluation': False
        }
        
        self.steps_time = {
            'data_preparation': 0,
            'model_training': 0,
            'model_evaluation': 0
        }
    
    def run_data_preparation(self, input_file: str = None,
                            sample_size: int = None,
                            nrows: int = None) -> bool:
        """
        Executa etapa de preparação de dados.
        
        Args:
            input_file: Arquivo de entrada
            sample_size: Tamanho da amostra
            nrows: Número de linhas a carregar (para teste)
        
        Returns:
            True se bem-sucedido
        """
        print_section("ETAPA 1: PREPARAÇÃO DE DADOS", char='=')
        
        try:
            start_time = time.time()
            
            prep = DataPreparation(config_path=self.config_path)
            prep.run_pipeline(
                input_file=input_file,
                output_dir='data/processed',
                sample_size=sample_size,
                nrows_load=nrows
            )
            
            self.steps_time['data_preparation'] = time.time() - start_time
            self.steps_completed['data_preparation'] = True
            
            return True
            
        except Exception as e:
            self.logger.error(f"Erro na preparação de dados: {str(e)}")
            return False
    
    def run_model_training(self) -> bool:
        """
        Executa etapa de treinamento do modelo.
        
        Returns:
            True se bem-sucedido
        """
        print_section("ETAPA 2: TREINAMENTO DO MODELO", char='=')
        
        try:
            start_time = time.time()
            
            trainer = SentimentModelTrainer(config_path=self.config_path)
            trainer.run_training_pipeline(
                train_data_path='data/processed/train.csv',
                output_dir='models'
            )
            
            self.steps_time['model_training'] = time.time() - start_time
            self.steps_completed['model_training'] = True
            
            return True
            
        except Exception as e:
            self.logger.error(f"Erro no treinamento: {str(e)}")
            return False
    
    def run_model_evaluation(self) -> bool:
        """
        Executa etapa de avaliação do modelo.
        
        Returns:
            True se bem-sucedido
        """
        print_section("ETAPA 3: AVALIAÇÃO DO MODELO", char='=')
        
        try:
            start_time = time.time()
            
            evaluator = ModelEvaluator(config_path=self.config_path)
            evaluator.run_evaluation_pipeline(
                test_data_path='data/processed/test.csv',
                model_dir='models',
                output_dir='reports'
            )
            
            self.steps_time['model_evaluation'] = time.time() - start_time
            self.steps_completed['model_evaluation'] = True
            
            return True
            
        except Exception as e:
            self.logger.error(f"Erro na avaliação: {str(e)}")
            return False
    
    def print_pipeline_summary(self, total_time: float) -> None:
        """
        Imprime resumo do pipeline.
        
        Args:
            total_time: Tempo total de execução
        """
        print_section("RESUMO DO PIPELINE MLOps", char='=')
        
        print("\nEtapas Executadas:")
        print("-" * 70)
        
        for step, completed in self.steps_completed.items():
            status = "✓ CONCLUÍDA" if completed else "✗ NÃO EXECUTADA"
            time_str = format_time(self.steps_time[step]) if completed else "N/A"
            
            step_name = step.replace('_', ' ').title()
            print(f"{step_name:25} {status:20} {time_str:>15}")
        
        print("-" * 70)
        print(f"\nTempo Total: {format_time(total_time)}")
        
        # Arquivos gerados
        print("\nArquivos Gerados:")
        print("-" * 70)
        
        if self.steps_completed['data_preparation']:
            print("📁 Dados Processados:")
            print("   • data/processed/train.csv")
            print("   • data/processed/test.csv")
        
        if self.steps_completed['model_training']:
            print("\n🤖 Modelos Treinados:")
            print("   • models/sentiment_model.pkl")
            print("   • models/vectorizer.pkl")
            print("   • models/model_metadata.json")
        
        if self.steps_completed['model_evaluation']:
            print("\n📊 Relatórios de Avaliação:")
            print("   • reports/metrics.json")
            print("   • reports/classification_report.txt")
            print("   • reports/confusion_matrix.png")
            print("   • reports/roc_curve.png")
            print("   • reports/performance_summary.png")
        
        print("\n" + "=" * 70)
        
        # Status final
        all_completed = all(self.steps_completed.values())
        if all_completed:
            print("\n✅ PIPELINE CONCLUÍDO COM SUCESSO!")
            print("\nPróximos passos:")
            print("1. Revise os relatórios em 'reports/'")
            print("2. Teste o modelo: python src/inference.py --interactive")
            print("3. Analise o notebook: jupyter notebook notebooks/01_exploratory_analysis.ipynb")
        else:
            print("\n⚠️  PIPELINE CONCLUÍDO COM AVISOS")
            print("Algumas etapas não foram executadas.")
    
    def run_full_pipeline(self, skip_steps: List[str] = None,
                         input_file: str = None,
                         sample_size: int = None,
                         nrows: int = None) -> None:
        """
        Executa pipeline completo.
        
        Args:
            skip_steps: Lista de etapas a pular
            input_file: Arquivo de entrada para dados
            sample_size: Tamanho da amostra
            nrows: Número de linhas a carregar (para teste)
        """
        if skip_steps is None:
            skip_steps = []
        
        start_time = time.time()
        
        # Banner inicial
        print("\n" + "=" * 80)
        print(" " * 15 + "PIPELINE MLOps NÍVEL 0 - ANÁLISE DE SENTIMENTOS")
        print(" " * 20 + "E-commerce Reviews Sentiment Analysis")
        print("=" * 80)
        
        print(f"\nProjeto: {self.config.get('project_name', 'sentiment-analysis')}")
        print(f"Versão: {self.config.get('version', '1.0.0')}")
        print(f"Configuração: {self.config_path}\n")
        
        # Etapa 1: Preparação de Dados
        if 'data_preparation' not in skip_steps:
            success = self.run_data_preparation(
                input_file=input_file,
                sample_size=sample_size,
                nrows=nrows
            )
            if not success:
                self.logger.error("Pipeline interrompido: Falha na preparação de dados")
                return
        else:
            print_section("ETAPA 1: PREPARAÇÃO DE DADOS - PULADA", char='=')
            self.logger.info("Preparação de dados pulada")
        
        # Etapa 2: Treinamento do Modelo
        if 'model_training' not in skip_steps:
            success = self.run_model_training()
            if not success:
                self.logger.error("Pipeline interrompido: Falha no treinamento")
                return
        else:
            print_section("ETAPA 2: TREINAMENTO DO MODELO - PULADA", char='=')
            self.logger.info("Treinamento pulado")
        
        # Etapa 3: Avaliação do Modelo
        if 'model_evaluation' not in skip_steps:
            success = self.run_model_evaluation()
            if not success:
                self.logger.error("Pipeline interrompido: Falha na avaliação")
                return
        else:
            print_section("ETAPA 3: AVALIAÇÃO DO MODELO - PULADA", char='=')
            self.logger.info("Avaliação pulada")
        
        # Resumo final
        total_time = time.time() - start_time
        self.print_pipeline_summary(total_time)


def main():
    """Função principal."""
    parser = argparse.ArgumentParser(
        description='Pipeline MLOps Nível 0 - Análise de Sentimentos',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Exemplos de uso:
  python pipeline.py                          # Executar pipeline completo
  python pipeline.py --skip-data              # Pular preparação de dados
  python pipeline.py --skip-training          # Pular treinamento
  python pipeline.py --skip-evaluation        # Pular avaliação
  python pipeline.py --input data/raw/reviews.csv  # Especificar arquivo de entrada
  python pipeline.py --sample-size 10000      # Usar amostra menor
  python pipeline.py --nrows 50000            # Carregar apenas primeiras 50k linhas
        """
    )
    
    # Argumentos do pipeline
    parser.add_argument('--config', type=str, default='config/config.yaml',
                       help='Arquivo de configuração')
    parser.add_argument('--skip-data', action='store_true',
                       help='Pular preparação de dados')
    parser.add_argument('--skip-training', action='store_true',
                       help='Pular treinamento do modelo')
    parser.add_argument('--skip-evaluation', action='store_true',
                       help='Pular avaliação do modelo')
    
    # Argumentos de dados
    parser.add_argument('--input', type=str,
                       help='Arquivo de entrada CSV')
    parser.add_argument('--sample-size', type=int,
                       help='Tamanho da amostra de dados')
    parser.add_argument('--nrows', type=int,
                       help='Número de linhas a carregar (para teste rápido)')
    
    args = parser.parse_args()
    
    # Montar lista de etapas a pular
    skip_steps = []
    if args.skip_data:
        skip_steps.append('data_preparation')
    if args.skip_training:
        skip_steps.append('model_training')
    if args.skip_evaluation:
        skip_steps.append('model_evaluation')
    
    # Verificar se todas as etapas foram puladas
    if len(skip_steps) == 3:
        print("⚠️  Todas as etapas foram puladas. Nada a executar.")
        return
    
    # Executar pipeline
    try:
        pipeline = MLOpsPipeline(config_path=args.config)
        pipeline.run_full_pipeline(
            skip_steps=skip_steps,
            input_file=args.input,
            sample_size=args.sample_size,
            nrows=args.nrows
        )
    except KeyboardInterrupt:
        print("\n\n⚠️  Pipeline interrompido pelo usuário")
    except Exception as e:
        print(f"\n\n❌ Erro fatal no pipeline: {str(e)}")
        raise


if __name__ == "__main__":
    main()
