"""
Script de preparação de dados para análise de sentimentos.

Este módulo implementa a estratégia de seleção e preprocessamento dos dados
do dataset Amazon Reviews, incluindo:
- Carregamento do dataset
- Seleção estratificada de amostras
- Balanceamento de classes
- Limpeza e preprocessamento de texto
- Divisão em conjuntos de treino e teste
"""

import pandas as pd
import numpy as np
import re
import os
import logging
from typing import Tuple, Optional
from sklearn.model_selection import train_test_split
import sys

# Adicionar diretório raiz ao path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils import (
    setup_logging, load_config, print_section, 
    format_time, ensure_dir
)
import time


class DataPreparation:
    """Classe para preparação e preprocessamento de dados."""
    
    def __init__(self, config_path: str = 'config/config.yaml'):
        """
        Inicializa o preparador de dados.
        
        Args:
            config_path: Caminho para arquivo de configuração
        """
        self.logger = setup_logging()
        self.config = load_config(config_path)
        self.data_config = self.config.get('data', {})
        
    def load_raw_data(self, file_path: Optional[str] = None, 
                      nrows: Optional[int] = None) -> pd.DataFrame:
        """
        Carrega dados brutos do CSV.
        
        Args:
            file_path: Caminho do arquivo CSV (usa config se None)
            nrows: Número de linhas a carregar (None = todas)
        
        Returns:
            DataFrame com dados brutos
        """
        if file_path is None:
            file_path = self.data_config.get('raw_data_path', 'data/raw/amazon_reviews.csv')
        
        self.logger.info(f"Carregando dados de: {file_path}")
        
        try:
            # Tentar carregar com cabeçalhos
            df = pd.read_csv(file_path, nrows=nrows)
            
            # Verificar se o CSV não tem cabeçalhos (Amazon Review Polarity dataset)
            # Se a primeira coluna parece ser um número (rating), adicionar cabeçalhos
            if df.columns[0] in ['1', '2', '3', '4', '5'] or str(df.columns[0]).isdigit():
                self.logger.info("Dataset sem cabeçalhos detectado. Adicionando cabeçalhos...")
                df = pd.read_csv(file_path, names=['rating', 'title', 'text'], nrows=nrows)
            
            self.logger.info(f"Dados carregados: {len(df)} registros, {len(df.columns)} colunas")
            return df
        except FileNotFoundError:
            self.logger.error(f"Arquivo não encontrado: {file_path}")
            raise
        except Exception as e:
            self.logger.error(f"Erro ao carregar dados: {str(e)}")
            raise
    
    def identify_columns(self, df: pd.DataFrame) -> Tuple[str, str]:
        """
        Identifica automaticamente colunas de rating e texto.
        
        Args:
            df: DataFrame com dados
        
        Returns:
            Tupla (coluna_rating, coluna_texto)
        """
        # Identificar coluna de rating
        rating_cols = ['rating', 'score', 'stars', 'Rating', 'Score', 'overall']
        rating_col = None
        for col in rating_cols:
            if col in df.columns:
                rating_col = col
                break
        
        # Identificar coluna de texto
        text_cols = ['text', 'review', 'reviewText', 'Text', 'Review', 'comment', 'body']
        text_col = None
        for col in text_cols:
            if col in df.columns:
                text_col = col
                break
        
        if rating_col is None or text_col is None:
            self.logger.error("Não foi possível identificar colunas necessárias")
            self.logger.info(f"Colunas disponíveis: {df.columns.tolist()}")
            raise ValueError("Colunas de rating ou texto não encontradas")
        
        self.logger.info(f"Colunas identificadas - Rating: '{rating_col}', Texto: '{text_col}'")
        return rating_col, text_col
    
    def create_sentiment_labels(self, df: pd.DataFrame, 
                                rating_col: str) -> pd.DataFrame:
        """
        Cria labels de sentimento baseado em ratings.
        
        Args:
            df: DataFrame com dados
            rating_col: Nome da coluna de rating
        
        Returns:
            DataFrame com coluna 'sentiment' adicionada
        """
        self.logger.info("Criando labels de sentimento...")
        
        # Verificar se é o dataset Amazon Review Polarity (ratings 1 e 2)
        unique_ratings = df[rating_col].unique()
        self.logger.info(f"Ratings únicos encontrados: {sorted(unique_ratings)}")
        
        # Amazon Review Polarity: 1 = negativo, 2 = positivo
        if set(unique_ratings).issubset({1, 2, '1', '2'}):
            self.logger.info("Dataset Amazon Review Polarity detectado (1=negativo, 2=positivo)")
            def classify_sentiment(rating):
                rating = int(rating)
                if rating == 2:
                    return 1  # Positivo
                elif rating == 1:
                    return 0  # Negativo
                else:
                    return -1  # Desconhecido
        else:
            # Dataset padrão com ratings 1-5
            self.logger.info("Dataset com escala 1-5 detectado")
            def classify_sentiment(rating):
                if rating >= 4:
                    return 1  # Positivo
                elif rating <= 2:
                    return 0  # Negativo
                else:
                    return -1  # Neutro (será removido)
        
        df['sentiment'] = df[rating_col].apply(classify_sentiment)
        
        # Estatísticas
        sentiment_counts = df['sentiment'].value_counts()
        self.logger.info(f"Distribuição de sentimentos:")
        self.logger.info(f"  Positivo (1): {sentiment_counts.get(1, 0)}")
        self.logger.info(f"  Negativo (0): {sentiment_counts.get(0, 0)}")
        self.logger.info(f"  Neutro (-1): {sentiment_counts.get(-1, 0)}")
        
        return df
    
    def clean_text(self, text: str) -> str:
        """
        Limpa e normaliza texto.
        
        Args:
            text: Texto a ser limpo
        
        Returns:
            Texto limpo
        """
        if pd.isna(text) or not isinstance(text, str):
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
    
    def preprocess_data(self, df: pd.DataFrame, text_col: str,
                       min_words: int = 5) -> pd.DataFrame:
        """
        Preprocessa dados: limpa texto e filtra por qualidade.
        
        Args:
            df: DataFrame com dados
            text_col: Nome da coluna de texto
            min_words: Mínimo de palavras por texto
        
        Returns:
            DataFrame preprocessado
        """
        self.logger.info("Preprocessando dados...")
        
        # Remover valores nulos
        initial_len = len(df)
        df = df.dropna(subset=[text_col])
        self.logger.info(f"Removidos {initial_len - len(df)} registros com texto nulo")
        
        # Limpar texto
        self.logger.info("Limpando textos...")
        df['cleaned_text'] = df[text_col].apply(self.clean_text)
        
        # Calcular número de palavras
        df['word_count'] = df['cleaned_text'].str.split().str.len()
        
        # Filtrar por mínimo de palavras
        initial_len = len(df)
        df = df[df['word_count'] >= min_words]
        self.logger.info(f"Removidos {initial_len - len(df)} registros com menos de {min_words} palavras")
        
        # Remover textos vazios
        df = df[df['cleaned_text'].str.len() > 0]
        
        self.logger.info(f"Dados preprocessados: {len(df)} registros restantes")
        return df
    
    def balance_and_sample(self, df: pd.DataFrame, 
                          sample_size: int = 50000,
                          balance_ratio: float = 0.5,
                          random_state: int = 42) -> pd.DataFrame:
        """
        Balanceia classes e seleciona amostra.
        
        Args:
            df: DataFrame com dados
            sample_size: Tamanho total da amostra
            balance_ratio: Proporção de positivos (0.5 = 50/50)
            random_state: Seed para reprodutibilidade
        
        Returns:
            DataFrame balanceado e amostrado
        """
        self.logger.info(f"Balanceando dados e selecionando amostra de {sample_size} registros...")
        
        # Remover neutros
        df = df[df['sentiment'] != -1]
        self.logger.info(f"Registros após remover neutros: {len(df)}")
        
        # Calcular tamanhos de amostra
        positive_size = int(sample_size * balance_ratio)
        negative_size = sample_size - positive_size
        
        # Separar por sentimento
        df_positive = df[df['sentiment'] == 1]
        df_negative = df[df['sentiment'] == 0]
        
        self.logger.info(f"Disponível - Positivo: {len(df_positive)}, Negativo: {len(df_negative)}")
        
        # Verificar se há registros suficientes
        if len(df_positive) < positive_size:
            self.logger.warning(f"Positivos insuficientes. Ajustando de {positive_size} para {len(df_positive)}")
            positive_size = len(df_positive)
        
        if len(df_negative) < negative_size:
            self.logger.warning(f"Negativos insuficientes. Ajustando de {negative_size} para {len(df_negative)}")
            negative_size = len(df_negative)
        
        # Amostrar
        df_positive_sample = df_positive.sample(n=positive_size, random_state=random_state)
        df_negative_sample = df_negative.sample(n=negative_size, random_state=random_state)
        
        # Combinar
        df_balanced = pd.concat([df_positive_sample, df_negative_sample], ignore_index=True)
        
        # Embaralhar
        df_balanced = df_balanced.sample(frac=1, random_state=random_state).reset_index(drop=True)
        
        self.logger.info(f"Amostra final: {len(df_balanced)} registros")
        self.logger.info(f"  Positivo: {len(df_positive_sample)} ({len(df_positive_sample)/len(df_balanced)*100:.1f}%)")
        self.logger.info(f"  Negativo: {len(df_negative_sample)} ({len(df_negative_sample)/len(df_balanced)*100:.1f}%)")
        
        return df_balanced
    
    def split_data(self, df: pd.DataFrame, test_size: float = 0.2,
                   random_state: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Divide dados em treino e teste.
        
        Args:
            df: DataFrame com dados
            test_size: Proporção de dados para teste
            random_state: Seed para reprodutibilidade
        
        Returns:
            Tupla (df_train, df_test)
        """
        self.logger.info(f"Dividindo dados em treino ({1-test_size:.0%}) e teste ({test_size:.0%})...")
        
        train_df, test_df = train_test_split(
            df, 
            test_size=test_size, 
            random_state=random_state,
            stratify=df['sentiment']
        )
        
        self.logger.info(f"Treino: {len(train_df)} registros")
        self.logger.info(f"Teste: {len(test_df)} registros")
        
        return train_df, test_df
    
    def save_processed_data(self, train_df: pd.DataFrame, test_df: pd.DataFrame,
                           output_dir: str = 'data/processed') -> None:
        """
        Salva dados processados.
        
        Args:
            train_df: DataFrame de treino
            test_df: DataFrame de teste
            output_dir: Diretório de saída
        """
        ensure_dir(output_dir)
        
        train_path = os.path.join(output_dir, 'train.csv')
        test_path = os.path.join(output_dir, 'test.csv')
        
        self.logger.info(f"Salvando dados processados em {output_dir}...")
        
        # Selecionar colunas relevantes
        columns_to_save = ['cleaned_text', 'sentiment', 'word_count']
        
        train_df[columns_to_save].to_csv(train_path, index=False)
        test_df[columns_to_save].to_csv(test_path, index=False)
        
        self.logger.info(f"Dados de treino salvos: {train_path}")
        self.logger.info(f"Dados de teste salvos: {test_path}")
    
    def run_pipeline(self, input_file: Optional[str] = None,
                    output_dir: str = 'data/processed',
                    sample_size: Optional[int] = None,
                    nrows_load: Optional[int] = None) -> None:
        """
        Executa pipeline completo de preparação de dados.
        
        Args:
            input_file: Arquivo de entrada (None = usar config)
            output_dir: Diretório de saída
            sample_size: Tamanho da amostra (None = usar config)
            nrows_load: Número de linhas a carregar inicialmente
        """
        start_time = time.time()
        print_section("PREPARAÇÃO DE DADOS - ANÁLISE DE SENTIMENTOS")
        
        try:
            # 1. Carregar dados
            print_section("1. Carregamento de Dados", char='-')
            df = self.load_raw_data(file_path=input_file, nrows=nrows_load)
            
            # 2. Identificar colunas
            print_section("2. Identificação de Colunas", char='-')
            rating_col, text_col = self.identify_columns(df)
            
            # 3. Criar labels de sentimento
            print_section("3. Criação de Labels de Sentimento", char='-')
            df = self.create_sentiment_labels(df, rating_col)
            
            # 4. Preprocessar dados
            print_section("4. Preprocessamento de Dados", char='-')
            min_words = self.data_config.get('min_words', 5)
            df = self.preprocess_data(df, text_col, min_words=min_words)
            
            # 5. Balancear e amostrar
            print_section("5. Balanceamento e Amostragem", char='-')
            if sample_size is None:
                sample_size = self.data_config.get('sample_size', 50000)
            
            balance_ratio = self.data_config.get('balance_ratio', 0.5)
            random_state = self.config.get('random_state', 42)
            
            df = self.balance_and_sample(
                df, 
                sample_size=sample_size,
                balance_ratio=balance_ratio,
                random_state=random_state
            )
            
            # 6. Dividir dados
            print_section("6. Divisão Treino/Teste", char='-')
            test_size = self.data_config.get('test_size', 0.2)
            train_df, test_df = self.split_data(df, test_size=test_size, random_state=random_state)
            
            # 7. Salvar dados processados
            print_section("7. Salvamento de Dados Processados", char='-')
            self.save_processed_data(train_df, test_df, output_dir=output_dir)
            
            # Resumo final
            elapsed_time = time.time() - start_time
            print_section("PIPELINE CONCLUÍDO COM SUCESSO!", char='=')
            print(f"Tempo total: {format_time(elapsed_time)}")
            print(f"Dados de treino: {len(train_df)} registros")
            print(f"Dados de teste: {len(test_df)} registros")
            print(f"Arquivos salvos em: {output_dir}")
            
        except Exception as e:
            self.logger.error(f"Erro no pipeline: {str(e)}")
            raise


def main():
    """Função principal para execução standalone."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Preparação de dados para análise de sentimentos')
    parser.add_argument('--input', type=str, help='Arquivo de entrada CSV')
    parser.add_argument('--output', type=str, default='data/processed', 
                       help='Diretório de saída')
    parser.add_argument('--sample-size', type=int, help='Tamanho da amostra')
    parser.add_argument('--nrows', type=int, help='Número de linhas a carregar (para teste)')
    parser.add_argument('--config', type=str, default='config/config.yaml',
                       help='Arquivo de configuração')
    
    args = parser.parse_args()
    
    # Executar pipeline
    prep = DataPreparation(config_path=args.config)
    prep.run_pipeline(
        input_file=args.input,
        output_dir=args.output,
        sample_size=args.sample_size,
        nrows_load=args.nrows
    )


if __name__ == "__main__":
    main()
