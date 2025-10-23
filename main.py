def main():
    import streamlit as st
    import pandas as pd
    import seaborn as sns
    import matplotlib.pyplot as plt
    from scipy.stats import pearsonr
    import numpy as np

    # Chargement du dataset (caché pour performance)
    @st.cache_data
    def load_data():
        return sns.load_dataset('tips')

    df = load_data()

    # Titre de l'app
    st.title("📊 Analyse de corrélation : Variables quantitatives")
    st.write("""
    Explorez les relations entre variables quantitatives du dataset Tips (244 notes de restaurant).  
    Sélectionnez deux variables numériques dans la sidebar pour voir :  
    - **Nuage de points** avec ligne de régression  
    - **Coefficient de corrélation** de Pearson  
    - **Statistiques descriptives** des deux variables  
    **Astuce** : Testez 'total_bill' et 'tip' pour voir une forte corrélation positive !
    """)

    # Titre de l'app
    st.title("�️ Étude de liaison entre deux variables : Dataset Tips")
    st.write("""
    Explorez les liens entre variables du dataset Tips (244 notes de restaurant).  
    Sélectionnez deux variables dans la sidebar pour voir :  
    - Un graphique adapté au type (qualitatif/quantitatif/mixtes).  
    - Des stats de liaison (χ² pour qualitatives, corrélation pour quantitatives).  
    **Astuce** : Testez 'total_bill' et 'tip' pour voir la corrélation, ou 'day' et 'tip' pour une analyse mixte !
    """)

    # Sidebar pour sélection
    st.sidebar.header("Sélection des variables")
    variables = df.select_dtypes(include=['object', 'int64', 'float64']).columns.tolist()  # Seulement les colonnes pertinentes
    var1 = st.sidebar.selectbox("Variable 1", variables, index=0)
    var2 = st.sidebar.selectbox("Variable 2", variables, index=1)

    # Nettoyage rapide des NaN pour l'analyse
    df_clean = df[[var1, var2]].dropna()

    if len(df_clean) == 0:
        st.error("Pas de données valides pour ces variables. Choisissez-en d'autres !")
    else:
        # Détection des types
        is_qual1 = df_clean[var1].dtype == 'object' or df_clean[var1].nunique() < 10  # Approximation pour qualitatif
        is_qual2 = df_clean[var2].dtype == 'object' or df_clean[var2].nunique() < 10
        
        if is_qual1 and is_qual2:
            # Deux variables qualitatives
            st.subheader(f"📊 Analyse qualitative : {var1} vs {var2}")
            
            # Tableau croisé
            crosstab = pd.crosstab(df_clean[var1], df_clean[var2])
            st.subheader("Tableau croisé des effectifs")
            st.dataframe(crosstab)
            
            # Test du χ²
            chi2, p_value, dof, expected = chi2_contingency(crosstab)
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Statistique χ²", f"{chi2:.2f}")
            with col2:
                st.metric("p-value", f"{p_value:.4f}", delta_color="inverse")
            st.write("**Interprétation** : Si p-value < 0.05, il y a une liaison significative.")
            
            # Graphique : Heatmap
            fig, ax = plt.subplots(figsize=(8, 6))
            sns.heatmap(crosstab, annot=True, fmt='d', cmap='Blues', ax=ax)
            ax.set_title(f"Heatmap : {var1} vs {var2}")
            st.pyplot(fig)
            
        elif not is_qual1 and not is_qual2:
            # Deux variables quantitatives
            st.subheader(f"📈 Analyse quantitative : {var1} vs {var2}")
            
            # Nuage de points
            fig, ax = plt.subplots(figsize=(8, 6))
            sns.scatterplot(data=df_clean, x=var1, y=var2, ax=ax)
            ax.set_title(f"Nuage de points : {var1} vs {var2}")
            st.pyplot(fig)
            
            # Corrélation
            correlation = df_clean[var1].corr(df_clean[var2])
            st.metric("Corrélation de Pearson", f"{correlation:.3f}", delta_color="normal")
            st.write("**Interprétation** : Valeur proche de 1/-1 = liaison forte positive/négative ; 0 = pas de liaison.")
            
        else:
            # Mixte (qual vs quant)
            qual_var = var1 if is_qual1 else var2
            quant_var = var2 if is_qual1 else var1
            st.subheader(f"🔄 Analyse mixte : {qual_var} (qual) vs {quant_var} (quant)")
            
            # Boxplot
            fig, ax = plt.subplots(figsize=(8, 6))
            sns.boxplot(data=df_clean, x=qual_var, y=quant_var, ax=ax)
            ax.set_title(f"Boxplot : Distribution de {quant_var} par {qual_var}")
            st.pyplot(fig)
            
            # Test ANOVA (si qual a >2 catégories) ou t-test (2 catégories) pour liaison
            from scipy.stats import f_oneway, ttest_ind
            groups = [df_clean[df_clean[qual_var] == cat][quant_var].dropna() for cat in df_clean[qual_var].unique()]
            if len(groups) == 2:
                t_stat, p_val = ttest_ind(groups[0], groups[1])
                test_name = "Test t de Student"
            else:
                t_stat, p_val = f_oneway(*groups)
                test_name = "ANOVA"
            col1, col2 = st.columns(2)
            with col1:
                st.metric(f"{test_name} (stat)", f"{t_stat:.2f}")
            with col2:
                st.metric("p-value", f"{p_val:.4f}", delta_color="inverse")
            st.write("**Interprétation** : Si p-value < 0.05, la moyenne de la variable quantitative diffère significativement par catégories.")

    # Aperçu du dataset en bas
    with st.expander("👀 Aperçu du dataset complet"):
        st.dataframe(df.head())
        st.write(f"Dimensions : {df.shape[0]} lignes, {df.shape[1]} colonnes")
        st.write("Variables disponibles : ", ", ".join(variables))


if __name__ == "__main__":
    main()
