import pandas as pd
import matplotlib.pyplot as plt
from wordcloud import WordCloud
from collections import Counter
import seaborn as sns

# Carregar dados processados
df = pd.read_csv('/home/ubuntu/processed_complaints.csv')

# Filtrar apenas negativas
df_neg = df[df['sentimento'] == 'Negativa']

# 1. Nuvem de Palavras (Geral Negativas)
text = " ".join(df_neg['cleaned_text'].astype(str))
wordcloud = WordCloud(width=800, height=400, background_color='white', colormap='Reds').generate(text)

plt.figure(figsize=(10, 5))
plt.imshow(wordcloud, interpolation='bilinear')
plt.axis('off')
plt.title('Nuvem de Palavras - Reclamações Negativas')
plt.savefig('/home/ubuntu/wordcloud_negativas.png')

# 2. Gráfico de Frequência por Categoria (Top 5 Produtos com mais reclamações negativas)
plt.figure(figsize=(12, 6))
top_products = df_neg['Product'].value_counts().head(5)
sns.barplot(x=top_products.values, y=top_products.index, palette='viridis')
plt.title('Top 5 Categorias com Reclamações Negativas')
plt.xlabel('Quantidade')
plt.savefig('/home/ubuntu/freq_categorias.png')

# 3. Principais temas de insatisfação (Baseado na coluna Issue)
plt.figure(figsize=(12, 6))
top_issues = df_neg['Issue'].value_counts().head(10)
sns.barplot(x=top_issues.values, y=top_issues.index, palette='magma')
plt.title('Principais Temas de Insatisfação')
plt.xlabel('Frequência')
plt.tight_layout()
plt.savefig('/home/ubuntu/top_issues.png')

print("Visualizações geradas com sucesso.")
