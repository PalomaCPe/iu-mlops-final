#!/usr/bin/env python3
"""
Script de Exemplo de Uso do Sistema de Análise de Sentimentos

Este script demonstra diferentes formas de usar o pipeline de análise
de sentimentos após o treinamento do modelo.
"""

import sys
import os

# Adicionar src ao path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.inference import SentimentPredictor


def exemplo_basico():
    """Exemplo básico de análise de sentimento."""
    print("="*70)
    print("EXEMPLO 1: Análise Básica de Sentimento")
    print("="*70)
    
    # Inicializar preditor
    predictor = SentimentPredictor(model_dir='models')
    
    # Textos de exemplo
    textos = [
        "This product exceeded my expectations! Highly recommended.",
        "Terrible quality. Broke after one day of use.",
        "Good value for money. Works as described."
    ]
    
    # Analisar cada texto
    for i, texto in enumerate(textos, 1):
        print(f"\n{i}. Analisando: '{texto}'")
        resultado = predictor.predict_sentiment(texto)
        
        print(f"   → Sentimento: {resultado['sentiment_label']}")
        if resultado['confidence']:
            print(f"   → Confiança: {resultado['confidence']:.2%}")


def exemplo_batch():
    """Exemplo de análise em batch."""
    print("\n" + "="*70)
    print("EXEMPLO 2: Análise em Batch")
    print("="*70)
    
    predictor = SentimentPredictor(model_dir='models')
    
    # Lista de avaliações
    avaliacoes = [
        "Best purchase ever! Love it!",
        "Not worth the money. Very disappointed.",
        "Product works fine. Decent quality.",
        "Amazing! Would buy again!",
        "Waste of money. Don't buy!"
    ]
    
    # Processar em batch
    resultados = predictor.predict_batch(avaliacoes)
    
    # Resumo
    positivos = sum(1 for r in resultados if r['sentiment'] == 1)
    negativos = len(resultados) - positivos
    
    print(f"\nTotal de avaliações analisadas: {len(resultados)}")
    print(f"Positivas: {positivos} ({positivos/len(resultados)*100:.1f}%)")
    print(f"Negativas: {negativos} ({negativos/len(resultados)*100:.1f}%)")
    
    # Mostrar detalhes
    print("\nDetalhes:")
    for i, (avaliacao, resultado) in enumerate(zip(avaliacoes, resultados), 1):
        emoji = "😊" if resultado['sentiment'] == 1 else "😞"
        print(f"{i}. {emoji} {resultado['sentiment_label']:9} - {avaliacao}")


def exemplo_interpretacao():
    """Exemplo com interpretação detalhada."""
    print("\n" + "="*70)
    print("EXEMPLO 3: Interpretação Detalhada")
    print("="*70)
    
    predictor = SentimentPredictor(model_dir='models')
    
    texto = """
    I recently purchased this product and I'm extremely satisfied with it.
    The quality is outstanding and it works perfectly. The delivery was fast
    and the customer service was very helpful. Definitely worth the price!
    """
    
    print(f"\nTexto original:\n{texto.strip()}")
    
    resultado = predictor.predict_sentiment(texto)
    
    print("\n" + "-"*70)
    print("ANÁLISE DETALHADA:")
    print("-"*70)
    print(f"Texto processado: {resultado['cleaned_text'][:100]}...")
    print(f"Número de palavras: {len(resultado['cleaned_text'].split())}")
    print(f"\nSentimento detectado: {resultado['sentiment_label']}")
    
    if resultado['confidence']:
        confianca = resultado['confidence']
        print(f"Confiança do modelo: {confianca:.2%}")
        
        # Barra visual de confiança
        bar_length = 50
        filled = int(bar_length * confianca)
        bar = '█' * filled + '░' * (bar_length - filled)
        print(f"[{bar}]")
        
        # Interpretação
        if confianca >= 0.9:
            print("\n✓ Alta confiança - Predição muito confiável")
        elif confianca >= 0.7:
            print("\n✓ Boa confiança - Predição confiável")
        elif confianca >= 0.5:
            print("\n⚠ Confiança moderada - Revisar resultado")
        else:
            print("\n⚠ Baixa confiança - Resultado incerto")


def exemplo_comparacao():
    """Exemplo comparando sentimentos similares."""
    print("\n" + "="*70)
    print("EXEMPLO 4: Comparação de Sentimentos Similares")
    print("="*70)
    
    predictor = SentimentPredictor(model_dir='models')
    
    # Pares de avaliações similares
    pares = [
        (
            "This is absolutely amazing! Best product ever!",
            "This is okay. Not bad, not great."
        ),
        (
            "Terrible experience. Would not recommend at all.",
            "Not the best experience, but acceptable."
        ),
        (
            "Love it! Exceeded all my expectations!",
            "It's fine. Does what it's supposed to do."
        )
    ]
    
    for i, (texto1, texto2) in enumerate(pares, 1):
        print(f"\nComparação {i}:")
        print("-" * 70)
        
        r1 = predictor.predict_sentiment(texto1)
        r2 = predictor.predict_sentiment(texto2)
        
        print(f"A: {texto1}")
        print(f"   → {r1['sentiment_label']} (conf: {r1['confidence']:.2%})")
        
        print(f"\nB: {texto2}")
        print(f"   → {r2['sentiment_label']} (conf: {r2['confidence']:.2%})")
        
        if r1['sentiment'] == r2['sentiment']:
            print("   ⚬ Ambos têm o mesmo sentimento")
        else:
            print("   ⚬ Sentimentos diferentes detectados")


def exemplo_casos_limite():
    """Exemplo com casos limite e desafiadores."""
    print("\n" + "="*70)
    print("EXEMPLO 5: Casos Limite e Desafiadores")
    print("="*70)
    
    predictor = SentimentPredictor(model_dir='models')
    
    casos = {
        "Muito Curto": "Good",
        "Sarcasmo": "Oh great, another broken product. Just perfect.",
        "Misto": "The product is good but the shipping was terrible.",
        "Neutro": "It arrived on time. Standard packaging.",
        "Emojis/Pontuação": "Wow!!! Amazing!!! 😍😍😍"
    }
    
    print("\nAnalisando casos desafiadores:\n")
    
    for tipo, texto in casos.items():
        resultado = predictor.predict_sentiment(texto)
        
        print(f"• {tipo}:")
        print(f"  Texto: '{texto}'")
        print(f"  Resultado: {resultado['sentiment_label']}", end='')
        if resultado['confidence']:
            print(f" ({resultado['confidence']:.2%})")
        else:
            print()
        print()


def main():
    """Função principal para executar todos os exemplos."""
    
    print("\n" + "="*70)
    print(" "*10 + "EXEMPLOS DE USO - ANÁLISE DE SENTIMENTOS")
    print("="*70)
    
    try:
        # Verificar se modelo existe
        if not os.path.exists('models/sentiment_model.pkl'):
            print("\n❌ ERRO: Modelo não encontrado!")
            print("Execute o treinamento primeiro:")
            print("  python pipeline.py")
            print("  ou")
            print("  python src/train_model.py")
            return
        
        # Executar exemplos
        exemplo_basico()
        exemplo_batch()
        exemplo_interpretacao()
        exemplo_comparacao()
        exemplo_casos_limite()
        
        # Conclusão
        print("\n" + "="*70)
        print("EXEMPLOS CONCLUÍDOS!")
        print("="*70)
        print("\nPara mais opções:")
        print("  • Modo interativo: python src/inference.py --interactive")
        print("  • Arquivo CSV: python src/inference.py --file dados.csv")
        print("  • Texto único: python src/inference.py --text 'Seu texto aqui'")
        print("="*70 + "\n")
        
    except Exception as e:
        print(f"\n❌ Erro ao executar exemplos: {str(e)}")
        print("Certifique-se de que o modelo foi treinado corretamente.")


if __name__ == "__main__":
    main()
