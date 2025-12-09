"""
Módulo de funções auxiliares para o pipeline de análise de sentimentos.

Este módulo contém funções utilitárias usadas em todo o projeto.
"""

import os
import yaml
import json
import pickle
import joblib
from datetime import datetime
from typing import Any, Dict, List
import logging


def setup_logging(log_level: str = 'INFO') -> logging.Logger:
    """
    Configura o sistema de logging.
    
    Args:
        log_level: Nível de logging (DEBUG, INFO, WARNING, ERROR, CRITICAL)
    
    Returns:
        Logger configurado
    """
    logging.basicConfig(
        level=getattr(logging, log_level),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    return logging.getLogger(__name__)


def load_config(config_path: str = 'config/config.yaml') -> Dict[str, Any]:
    """
    Carrega arquivo de configuração YAML.
    
    Args:
        config_path: Caminho para o arquivo de configuração
    
    Returns:
        Dicionário com configurações
    """
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    return config


def save_config(config: Dict[str, Any], config_path: str = 'config/config.yaml') -> None:
    """
    Salva configurações em arquivo YAML.
    
    Args:
        config: Dicionário com configurações
        config_path: Caminho para salvar o arquivo
    """
    os.makedirs(os.path.dirname(config_path), exist_ok=True)
    with open(config_path, 'w', encoding='utf-8') as f:
        yaml.dump(config, f, default_flow_style=False)


def save_model(model: Any, model_path: str) -> None:
    """
    Salva modelo treinado usando joblib.
    
    Args:
        model: Modelo treinado
        model_path: Caminho para salvar o modelo
    """
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    joblib.dump(model, model_path)
    logging.info(f"Modelo salvo em: {model_path}")


def load_model(model_path: str) -> Any:
    """
    Carrega modelo treinado.
    
    Args:
        model_path: Caminho do modelo
    
    Returns:
        Modelo carregado
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Modelo não encontrado em: {model_path}")
    
    model = joblib.load(model_path)
    logging.info(f"Modelo carregado de: {model_path}")
    return model


def save_metrics(metrics: Dict[str, Any], output_path: str) -> None:
    """
    Salva métricas em arquivo JSON.
    
    Args:
        metrics: Dicionário com métricas
        output_path: Caminho para salvar as métricas
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Adicionar timestamp
    metrics['timestamp'] = datetime.now().isoformat()
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=4, ensure_ascii=False)
    
    logging.info(f"Métricas salvas em: {output_path}")


def load_metrics(metrics_path: str) -> Dict[str, Any]:
    """
    Carrega métricas de arquivo JSON.
    
    Args:
        metrics_path: Caminho do arquivo de métricas
    
    Returns:
        Dicionário com métricas
    """
    with open(metrics_path, 'r', encoding='utf-8') as f:
        metrics = json.load(f)
    return metrics


def create_directory_structure(base_path: str = '.') -> None:
    """
    Cria estrutura de diretórios do projeto.
    
    Args:
        base_path: Caminho base do projeto
    """
    directories = [
        'data/raw',
        'data/processed',
        'models',
        'reports',
        'config',
        'notebooks',
        'src'
    ]
    
    for directory in directories:
        dir_path = os.path.join(base_path, directory)
        os.makedirs(dir_path, exist_ok=True)
    
    logging.info("Estrutura de diretórios criada com sucesso")


def get_timestamp() -> str:
    """
    Retorna timestamp atual formatado.
    
    Returns:
        String com timestamp
    """
    return datetime.now().strftime('%Y%m%d_%H%M%S')


def print_section(title: str, char: str = '=', width: int = 80) -> None:
    """
    Imprime seção formatada no console.
    
    Args:
        title: Título da seção
        char: Caractere para a linha
        width: Largura da linha
    """
    print('\n' + char * width)
    print(title.center(width))
    print(char * width + '\n')


def format_time(seconds: float) -> str:
    """
    Formata tempo em segundos para formato legível.
    
    Args:
        seconds: Tempo em segundos
    
    Returns:
        String formatada (ex: "2h 30m 45s")
    """
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    
    parts = []
    if hours > 0:
        parts.append(f"{hours}h")
    if minutes > 0:
        parts.append(f"{minutes}m")
    if secs > 0 or not parts:
        parts.append(f"{secs}s")
    
    return ' '.join(parts)


def validate_file_exists(file_path: str, file_description: str = "Arquivo") -> None:
    """
    Valida se arquivo existe, levanta exceção caso contrário.
    
    Args:
        file_path: Caminho do arquivo
        file_description: Descrição do arquivo para mensagem de erro
    
    Raises:
        FileNotFoundError: Se arquivo não existir
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"{file_description} não encontrado: {file_path}")


def get_project_root() -> str:
    """
    Retorna o diretório raiz do projeto.
    
    Returns:
        Caminho absoluto do diretório raiz
    """
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def ensure_dir(directory: str) -> None:
    """
    Garante que um diretório existe, criando-o se necessário.
    
    Args:
        directory: Caminho do diretório
    """
    os.makedirs(directory, exist_ok=True)


if __name__ == "__main__":
    # Teste das funções utilitárias
    logger = setup_logging()
    logger.info("Módulo de utilitários carregado com sucesso")
    
    # Teste de formatação de tempo
    print(f"Exemplo de formatação de tempo: {format_time(7325)}")  # 2h 2m 5s
    
    # Teste de timestamp
    print(f"Timestamp atual: {get_timestamp()}")
