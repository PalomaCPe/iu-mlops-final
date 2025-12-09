"""
Script de inferência para análise de sentimentos.

Este módulo implementa a inferência usando o modelo treinado, permitindo:
- Predição de sentimento para novos textos
- Análise de múltiplas avaliações
- Modo batch e modo interativo
- Interpretação de probabilidades
"""

import pandas as pd
import numpy as np
import os
import sys
import re
from typing import List, Dict, Any, Union
import warnings
warnings.filterwarnings('ignore')

# Adicionar diretório raiz ao path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils import setup_logging, load_model, print_section


class SentimentPredictor:
    """Classe para inferência de análise de sentimentos."""
    
    def __init__(self, model_dir: str = 'models'):
        """
        Inicializa o preditor de sentimentos.
        
        Args:
            model_dir: Diretório dos modelos treinados
        """
        self.logger = setup_logging()
        self.model_dir = model_dir
        self.model = None
        self.vectorizer = None
        self._load_artifacts()
    
    def _load_artifacts(self) -> None:
        """Carrega modelo e vetorizador."""
        self.logger.info("Carregando artefatos do modelo...")
        
        model_path = os.path.join(self.model_dir, 'sentiment_model.pkl')
        vectorizer_path = os.path.join(self.model_dir, 'vectorizer.pkl')
        
        try:
            self.model = load_model(model_path)
            self.vectorizer = load_model(vectorizer_path)
            self.logger.info("Artefatos carregados com sucesso")
        except FileNotFoundError as e:
            self.logger.error(f"Erro ao carregar artefatos: {str(e)}")
            self.logger.error("Certifique-se de que o modelo foi treinado primeiro.")
            raise
    
    def clean_text(self, text: str) -> str:
        """
        Limpa e normaliza texto para predição.
        
        Args:
            text: Texto a ser limpo
        
        Returns:
            Texto limpo
        """
        if not isinstance(text, str):
            return ""
        
        # Converter para minúsculas
        text = text.lower()
        
        # Remover URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        
        # Remover emails
        text = re.sub(r'\S+@\S+', '', text)
        
        # Remover HTML tags
        text = re.sub(r'<.*?>', '', text)
        
        # Remover caracteres especiais mantendo pontuação básica
        text = re.sub(r'[^a-zA-Z0-9\s.,!?]', '', text)
        
        # Remover espaços múltiplos
        text = re.sub(r'\s+', ' ', text)
        
        # Remover espaços no início e fim
        text = text.strip()
        
        return text
    
    def predict_sentiment(self, text: str, return_proba: bool = True) -> Dict[str, Any]:
        """
        Prediz sentimento de um texto.
        
        Args:
            text: Texto a ser analisado
            return_proba: Se True, retorna probabilidades
        
        Returns:
            Dicionário com predição e informações adicionais
        """
        # Limpar texto
        cleaned_text = self.clean_text(text)
        
        if not cleaned_text:
            return {
                'original_text': text,
                'cleaned_text': cleaned_text,
                'sentiment': 'unknown',
                'sentiment_label': 'Texto vazio',
                'confidence': 0.0,
                'error': 'Texto vazio ou inválido'
            }
        
        # Vetorizar
        text_vec = self.vectorizer.transform([cleaned_text])
        
        # Predição
        prediction = self.model.predict(text_vec)[0]
        
        # Probabilidade/confiança
        if hasattr(self.model, 'predict_proba'):
            proba = self.model.predict_proba(text_vec)[0]
            confidence = proba[prediction]
        elif hasattr(self.model, 'decision_function'):
            decision = self.model.decision_function(text_vec)[0]
            # Normalizar para 0-1
            confidence = 1 / (1 + np.exp(-decision))
            if prediction == 0:
                confidence = 1 - confidence
        else:
            confidence = None
        
        # Preparar resultado
        sentiment_label = 'Positivo' if prediction == 1 else 'Negativo'
        
        result = {
            'original_text': text,
            'cleaned_text': cleaned_text,
            'sentiment': int(prediction),
            'sentiment_label': sentiment_label,
            'confidence': float(confidence) if confidence is not None else None
        }
        
        return result
    
    def predict_batch(self, texts: List[str]) -> List[Dict[str, Any]]:
        """
        Prediz sentimento para múltiplos textos.
        
        Args:
            texts: Lista de textos
        
        Returns:
            Lista de dicionários com predições
        """
        self.logger.info(f"Processando batch de {len(texts)} textos...")
        
        results = []
        for text in texts:
            result = self.predict_sentiment(text)
            results.append(result)
        
        return results
    
    def predict_from_file(self, file_path: str, text_column: str = 'text',
                         output_path: str = None) -> pd.DataFrame:
        """
        Prediz sentimentos de um arquivo CSV.
        
        Args:
            file_path: Caminho do arquivo CSV
            text_column: Nome da coluna com textos
            output_path: Caminho para salvar resultados (opcional)
        
        Returns:
            DataFrame com predições
        """
        self.logger.info(f"Carregando dados de: {file_path}")
        
        df = pd.read_csv(file_path)
        
        if text_column not in df.columns:
            raise ValueError(f"Coluna '{text_column}' não encontrada no arquivo")
        
        self.logger.info(f"Processando {len(df)} registros...")
        
        # Fazer predições
        results = self.predict_batch(df[text_column].tolist())
        
        # Adicionar ao DataFrame
        df['predicted_sentiment'] = [r['sentiment'] for r in results]
        df['sentiment_label'] = [r['sentiment_label'] for r in results]
        df['confidence'] = [r['confidence'] for r in results]
        
        # Salvar se caminho fornecido
        if output_path:
            df.to_csv(output_path, index=False)
            self.logger.info(f"Resultados salvos em: {output_path}")
        
        return df
    
    def interactive_mode(self) -> None:
        """Modo interativo para análise de sentimentos."""
        print_section("MODO INTERATIVO - ANÁLISE DE SENTIMENTOS")
        print("Digite 'sair' para encerrar\n")
        
        while True:
            # Obter input do usuário
            text = input("Digite o texto para análise: ").strip()
            
            # Verificar comando de saída
            if text.lower() in ['sair', 'exit', 'quit', 'q']:
                print("\nEncerrando modo interativo...")
                break
            
            if not text:
                print("⚠️  Texto vazio. Tente novamente.\n")
                continue
            
            # Fazer predição
            result = self.predict_sentiment(text)
            
            # Exibir resultado
            print("\n" + "="*70)
            print("RESULTADO DA ANÁLISE")
            print("="*70)
            print(f"Texto original: {result['original_text'][:100]}...")
            print(f"Sentimento: {result['sentiment_label']}")
            
            if result['confidence'] is not None:
                print(f"Confiança: {result['confidence']:.2%}")
                
                # Barra de confiança visual
                bar_length = 40
                filled = int(bar_length * result['confidence'])
                bar = '█' * filled + '░' * (bar_length - filled)
                print(f"[{bar}]")
            
            print("="*70 + "\n")
    
    def analyze_text_samples(self, samples: List[str] = None) -> None:
        """
        Analisa amostras de texto de exemplo.
        
        Args:
            samples: Lista de textos de exemplo (usa exemplos padrão se None)
        """
        if samples is None:
            samples = [
                "This product is absolutely amazing! Best purchase ever!",
                "Terrible quality. Broke after one day. Very disappointed.",
                "The item arrived quickly and works as expected.",
                "Worst experience ever. Would not recommend to anyone.",
                "Great value for money. Very satisfied with my purchase!",
                "Poor customer service. Product didn't match description."
            ]
        
        print_section("ANÁLISE DE AMOSTRAS DE TEXTO")
        
        for i, text in enumerate(samples, 1):
            result = self.predict_sentiment(text)
            
            print(f"\n{i}. Texto: {text}")
            print(f"   Sentimento: {result['sentiment_label']}", end='')
            
            if result['confidence'] is not None:
                print(f" (Confiança: {result['confidence']:.2%})")
            else:
                print()
        
        print("\n" + "="*70)


def main():
    """Função principal para execução standalone."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Inferência de análise de sentimentos')
    parser.add_argument('--text', type=str, help='Texto para análise')
    parser.add_argument('--file', type=str, help='Arquivo CSV com textos')
    parser.add_argument('--text-column', type=str, default='text',
                       help='Nome da coluna com textos no arquivo')
    parser.add_argument('--output', type=str, help='Arquivo de saída para resultados')
    parser.add_argument('--interactive', action='store_true',
                       help='Modo interativo')
    parser.add_argument('--examples', action='store_true',
                       help='Executar com exemplos')
    parser.add_argument('--model-dir', type=str, default='models',
                       help='Diretório dos modelos')
    
    args = parser.parse_args()
    
    # Inicializar preditor
    try:
        predictor = SentimentPredictor(model_dir=args.model_dir)
    except Exception as e:
        print(f"Erro ao carregar modelo: {str(e)}")
        print("Execute o treinamento primeiro: python src/train_model.py")
        return
    
    # Modo interativo
    if args.interactive:
        predictor.interactive_mode()
        return
    
    # Exemplos
    if args.examples:
        predictor.analyze_text_samples()
        return
    
    # Análise de texto único
    if args.text:
        result = predictor.predict_sentiment(args.text)
        
        print_section("RESULTADO DA ANÁLISE")
        print(f"Texto: {result['original_text']}")
        print(f"Sentimento: {result['sentiment_label']}")
        if result['confidence'] is not None:
            print(f"Confiança: {result['confidence']:.2%}")
        return
    
    # Análise de arquivo
    if args.file:
        df = predictor.predict_from_file(
            args.file,
            text_column=args.text_column,
            output_path=args.output
        )
        
        print_section("RESUMO DOS RESULTADOS")
        print(f"Total de textos analisados: {len(df)}")
        print(f"\nDistribuição de sentimentos:")
        print(df['sentiment_label'].value_counts())
        
        if 'confidence' in df.columns:
            print(f"\nConfiança média: {df['confidence'].mean():.2%}")
        
        return
    
    # Se nenhum argumento, mostrar ajuda
    print("Nenhum argumento fornecido. Use --help para ver opções.")
    print("\nExemplos de uso:")
    print("  python src/inference.py --text 'Great product!'")
    print("  python src/inference.py --file data.csv --output results.csv")
    print("  python src/inference.py --interactive")
    print("  python src/inference.py --examples")


if __name__ == "__main__":
    main()
