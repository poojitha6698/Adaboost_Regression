import matplotlib.pyplot as plt
import seaborn as sns
import os


os.makedirs('images', exist_ok=True)


def generate_eda(df):

    # Correlation Heatmap
    plt.figure(figsize=(12, 8))
    sns.heatmap(df.corr(), annot=True, cmap='coolwarm')
    plt.title('Correlation Heatmap')
    plt.tight_layout()
    plt.savefig('images/correlation_heatmap.png')
    plt.close()

    # Pairplot
    sns.pairplot(df)
    plt.savefig('images/pairplot.png')
    plt.close()

    # Distribution Plot
    df.hist(figsize=(15, 10))
    plt.tight_layout()
    plt.savefig('images/distribution_plot.png')
    plt.close() 