def main():
    import streamlit as st
    import pandas as pd
    import seaborn as sns
    import matplotlib.pyplot as plt
    from scipy.stats import pearsonr, spearmanr
    import numpy as np
    from sklearn.linear_model import LinearRegression
    from sklearn.metrics import r2_score
    import os

    # Configuration de la page
    st.set_page_config(page_title="Analyse Quantitative Complète", layout="wide")

    # Chargement du dataset (local d'abord, puis online si nécessaire)
    @st.cache_data
    def load_data():
        # Essayer de charger localement d'abord
        if os.path.exists('tips_dataset.csv'):
            return pd.read_csv('tips_dataset.csv')
        else:
            # Fallback: charger depuis seaborn et sauvegarder
            df = sns.load_dataset('tips')
            df.to_csv('tips_dataset.csv', index=False)
            return df

    df = load_data()

    # Titre de l'app
    st.title("📊 Analyse Quantitative Complète : Variables Bivariées")
    st.write("""
    **Analyse complète des relations entre variables quantitatives** incluant :
    - Données groupées et représentations graphiques
    - Covariance et corrélation linéaire
    - Droite des moindres carrés
    - Tests statistiques avancés
    """)

    # Explication détaillée du dataset
    with st.expander("📖 À propos du Dataset Tips (MODE HORS LIGNE)", expanded=False):
        st.markdown("""
        ## 🍽️ Dataset Tips - Données de Restaurant (Local)
        
        ✅ **Ce dataset est maintenant sauvegardé localement** (`tips_dataset.csv`) pour fonctionner sans connexion Internet !
        
        Ce dataset contient **244 observations** de notes de restaurant collectées par un serveur 
        sur plusieurs mois. Il est parfait pour étudier les relations entre variables quantitatives.
        
        ### 📊 Variables quantitatives disponibles :
        
        - **`total_bill`** : Montant total de l'addition (en dollars) - Range: 3.07$ à 50.81$
        - **`tip`** : Montant du pourboire donné (en dollars) - Range: 1.00$ à 10.00$  
        - **`size`** : Nombre de personnes à la table - Range: 1 à 6 personnes
        
        ### 🎯 Concepts statistiques illustrés :
        - **Covariance** : Mesure de variation conjointe entre deux variables
        - **Corrélation linéaire** : Force et direction de la relation linéaire
        - **Droite des moindres carrés** : Meilleure droite de régression au sens des moindres carrés
        - **Données groupées** : Analyse par sous-groupes
        """)

    # Aperçu rapide du dataset
    st.subheader("📋 Aperçu du Dataset")
    col_info1, col_info2, col_info3 = st.columns(3)
    
    with col_info1:
        st.metric("Observations", len(df))
        st.metric("Variables quanti.", len(df.select_dtypes(include=['int64', 'float64']).columns))
        
    with col_info2:
        st.metric("Variables quali.", len(df.select_dtypes(include=['object', 'category']).columns))
        st.metric("Valeurs manquantes", df.isnull().sum().sum())
        
    with col_info3:
        st.metric("Fichier local", "✅ Disponible" if os.path.exists('tips_dataset.csv') else "❌ Manquant")

    # Sidebar pour sélection
    st.sidebar.header("🔧 Sélection des variables")
    
    # Seulement les variables numériques (quantitatives)
    numeric_vars = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
    
    if len(numeric_vars) < 2:
        st.error("Le dataset doit contenir au moins 2 variables quantitatives!")
        return
    
    var1 = st.sidebar.selectbox("Variable X (quantitative)", numeric_vars, index=0)
    var2 = st.sidebar.selectbox("Variable Y (quantitative)", numeric_vars, index=1 if len(numeric_vars) > 1 else 0)

    # Options d'analyse avancées
    st.sidebar.header("🎯 Options d'analyse")
    show_regression = st.sidebar.checkbox("Droite des moindres carrés", value=True)
    show_confidence = st.sidebar.checkbox("Intervalle de confiance", value=False)
    show_grouping = st.sidebar.checkbox("Données groupées", value=True)
    correlation_type = st.sidebar.selectbox("Type de corrélation", ["Pearson", "Spearman"])
    
    # Variable de groupement pour les données groupées
    if show_grouping:
        categorical_vars = df.select_dtypes(include=['object', 'category']).columns.tolist()
        if categorical_vars:
            group_var = st.sidebar.selectbox("Variable de groupement", categorical_vars, index=0)
        else:
            show_grouping = False
            st.sidebar.warning("Aucune variable catégorielle disponible pour le groupement")

    # Nettoyage des données
    df_clean = df[[var1, var2]].dropna()
    
    if df_clean.empty:
        st.error("Aucune donnée disponible après suppression des valeurs manquantes!")
        return

    # ================ CALCULS STATISTIQUES ================
    
    # Calculs de base
    n = len(df_clean)
    mean_x = df_clean[var1].mean()
    mean_y = df_clean[var2].mean()
    std_x = df_clean[var1].std()
    std_y = df_clean[var2].std()
    
    # Covariance
    covariance = df_clean[var1].cov(df_clean[var2])
    
    # Corrélation
    if correlation_type == "Pearson":
        corr_coef, p_value = pearsonr(df_clean[var1], df_clean[var2])
        corr_method = "Pearson"
    else:
        corr_coef, p_value = spearmanr(df_clean[var1], df_clean[var2])
        corr_method = "Spearman"

    # Régression linéaire (moindres carrés)
    X = df_clean[var1].values.reshape(-1, 1)
    y = df_clean[var2].values
    model = LinearRegression()
    model.fit(X, y)
    y_pred = model.predict(X)
    r2 = r2_score(y, y_pred)
    
    # Coefficients de la droite
    slope = model.coef_[0]
    intercept = model.intercept_
    
    # Calcul des résidus
    residuals = y - y_pred
    mse = np.mean(residuals**2)
    rmse = np.sqrt(mse)

    # ================ AFFICHAGE PRINCIPAL ================
    
    # Layout en colonnes
    col1, col2 = st.columns([2.5, 1.5])

    with col1:
        st.subheader(f"🔍 Analyse graphique : {var1} vs {var2}")
        
        # Création du graphique principal
        fig, ax = plt.subplots(figsize=(12, 8))
        
        # Nuage de points avec groupement optionnel
        if show_grouping and 'group_var' in locals():
            df_with_group = df[[var1, var2, group_var]].dropna()
            groups = df_with_group[group_var].unique()
            colors = plt.cm.Set1(np.linspace(0, 1, len(groups)))
            
            for i, group in enumerate(groups):
                mask = df_with_group[group_var] == group
                ax.scatter(df_with_group[mask][var1], df_with_group[mask][var2], 
                          alpha=0.7, s=60, color=colors[i], label=f'{group_var}={group}')
            ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        else:
            ax.scatter(df_clean[var1], df_clean[var2], alpha=0.6, s=50, color='steelblue')
        
        # Droite des moindres carrés
        if show_regression:
            x_line = np.linspace(df_clean[var1].min(), df_clean[var1].max(), 100)
            y_line = slope * x_line + intercept
            ax.plot(x_line, y_line, color='red', linewidth=3, 
                   label=f'Droite des moindres carrés\ny = {slope:.3f}x + {intercept:.3f}')
            ax.legend()
        
        # Intervalle de confiance
        if show_confidence:
            from scipy import stats
            t_val = stats.t.ppf(0.975, n-2)
            se = np.sqrt(mse * (1/n + (df_clean[var1] - mean_x)**2 / np.sum((df_clean[var1] - mean_x)**2)))
            ci = t_val * se
            
            sorted_indices = np.argsort(df_clean[var1])
            x_sorted = df_clean[var1].iloc[sorted_indices]
            y_pred_sorted = y_pred[sorted_indices]
            ci_sorted = ci.iloc[sorted_indices] if hasattr(ci, 'iloc') else ci[sorted_indices]
            
            ax.fill_between(x_sorted, y_pred_sorted - ci_sorted, y_pred_sorted + ci_sorted, 
                           alpha=0.2, color='red', label='IC 95%')
        
        ax.set_xlabel(f'{var1}', fontsize=12)
        ax.set_ylabel(f'{var2}', fontsize=12)
        ax.set_title(f'Relation entre {var1} et {var2}', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        st.pyplot(fig)

    with col2:
        st.subheader("📊 Statistiques clés")
        
        # Métriques principales
        st.metric("Observations (n)", n)
        st.metric(f"Corrélation {corr_method}", f"{corr_coef:.4f}")
        st.metric("Covariance", f"{covariance:.4f}")
        st.metric("R² (ajustement)", f"{r2:.4f}")
        
        # Interprétation de la corrélation
        st.subheader("🎯 Interprétation")
        
        if abs(corr_coef) < 0.1:
            interpretation = "Très faible"
            color = "🔴"
        elif abs(corr_coef) < 0.3:
            interpretation = "Faible" 
            color = "🟠"
        elif abs(corr_coef) < 0.5:
            interpretation = "Modérée"
            color = "🟡"
        elif abs(corr_coef) < 0.7:
            interpretation = "Forte"
            color = "🟢"
        else:
            interpretation = "Très forte"
            color = "🟢"
        
        st.write(f"{color} **Corrélation {interpretation}**")
        
        # Test de significativité
        if p_value < 0.001:
            significance = "*** (p < 0.001)"
        elif p_value < 0.01:
            significance = "** (p < 0.01)"
        elif p_value < 0.05:
            significance = "* (p < 0.05)"
        else:
            significance = "NS (non significatif)"
        
        st.write(f"**Significativité** : {significance}")

    # ================ SECTION THÉORIQUE ================
    
    st.subheader("📚 Concepts théoriques détaillés")
    
    col_theory1, col_theory2 = st.columns(2)
    
    with col_theory1:
        st.markdown("### 🧮 **Covariance**")
        st.write(f"**Valeur** : {covariance:.4f}")
        st.latex(r"Cov(X,Y) = \frac{1}{n-1} \sum_{i=1}^{n} (x_i - \bar{x})(y_i - \bar{y})")
        st.write("""
        **Interprétation** :
        - **> 0** : Variables varient dans le même sens
        - **< 0** : Variables varient en sens opposé  
        - **= 0** : Pas de relation linéaire
        """)
        
        st.markdown("### 📏 **Corrélation linéaire**")
        st.write(f"**Valeur** : {corr_coef:.4f}")
        st.latex(r"r = \frac{Cov(X,Y)}{\sigma_X \cdot \sigma_Y}")
        st.write("""
        **Avantages** :
        - Sans unité (entre -1 et +1)
        - Mesure la **force** de la relation linéaire
        - Invariant par transformation affine
        """)
    
    with col_theory2:
        st.markdown("### 📐 **Droite des moindres carrés**")
        st.write(f"**Équation** : y = {slope:.3f}x + {intercept:.3f}")
        st.latex(r"y = ax + b \text{ où } a = \frac{Cov(X,Y)}{Var(X)}")
        
        st.write(f"""
        **Coefficient directeur (a)** : {slope:.4f}
        - Si X augmente d'1 unité, Y varie de {slope:.4f} unités
        
        **Ordonnée à l'origine (b)** : {intercept:.4f}
        - Valeur de Y quand X = 0
        
        **Principe** : Minimise la somme des carrés des résidus
        """)
        
        st.latex(r"\min \sum_{i=1}^{n} (y_i - \hat{y_i})^2")
        
        st.write(f"""
        **Qualité de l'ajustement** :
        - **R² = {r2:.4f}** ({r2*100:.1f}% de variance expliquée)
        - **RMSE = {rmse:.4f}** (erreur quadratique moyenne)
        """)

    # ================ DONNÉES GROUPÉES ================
    
    if show_grouping and 'group_var' in locals():
        st.subheader(f"👥 Analyse par groupes ({group_var})")
        
        # Calculs par groupe
        grouped_stats = []
        df_with_group = df[[var1, var2, group_var]].dropna()
        
        for group in df_with_group[group_var].unique():
            mask = df_with_group[group_var] == group
            group_data = df_with_group[mask]
            
            if len(group_data) > 1:
                corr_group, p_group = pearsonr(group_data[var1], group_data[var2])
                cov_group = group_data[var1].cov(group_data[var2])
                
                grouped_stats.append({
                    'Groupe': group,
                    'N': len(group_data),
                    'Corrélation': corr_group,
                    'P-value': p_group,
                    'Covariance': cov_group,
                    f'Moy_{var1}': group_data[var1].mean(),
                    f'Moy_{var2}': group_data[var2].mean()
                })
        
        if grouped_stats:
            df_grouped = pd.DataFrame(grouped_stats)
            st.dataframe(df_grouped.round(4), use_container_width=True)
            
            # Graphique en barres des corrélations par groupe
            fig_bar, ax_bar = plt.subplots(figsize=(10, 6))
            bars = ax_bar.bar(df_grouped['Groupe'], df_grouped['Corrélation'], 
                             color=['green' if x > 0 else 'red' for x in df_grouped['Corrélation']])
            ax_bar.set_xlabel(f'{group_var}')
            ax_bar.set_ylabel('Coefficient de corrélation')
            ax_bar.set_title(f'Corrélation {var1} vs {var2} par {group_var}')
            ax_bar.axhline(y=0, color='black', linestyle='-', alpha=0.5)
            ax_bar.grid(True, alpha=0.3)
            
            # Ajouter les valeurs sur les barres
            for bar in bars:
                height = bar.get_height()
                ax_bar.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                           f'{height:.3f}', ha='center', va='bottom')
            
            plt.tight_layout()
            st.pyplot(fig_bar)

    # ================ STATISTIQUES DESCRIPTIVES ================
    
    st.subheader("📋 Statistiques descriptives complètes")
    
    stats_df = pd.DataFrame({
        'Variable': [var1, var2],
        'Moyenne': [mean_x, mean_y],
        'Médiane': [df_clean[var1].median(), df_clean[var2].median()],
        'Écart-type': [std_x, std_y],
        'Variance': [df_clean[var1].var(), df_clean[var2].var()],
        'Min': [df_clean[var1].min(), df_clean[var2].min()],
        'Max': [df_clean[var1].max(), df_clean[var2].max()],
        'Q1': [df_clean[var1].quantile(0.25), df_clean[var2].quantile(0.25)],
        'Q3': [df_clean[var1].quantile(0.75), df_clean[var2].quantile(0.75)]
    })
    
    st.dataframe(stats_df.round(3), use_container_width=True)

    # Formules détaillées
    with st.expander("🔢 Formules mathématiques détaillées"):
        st.markdown("""
        ### 📐 Droite des moindres carrés - Méthode complète
        
        **1. Principe** : Trouver la droite y = ax + b qui minimise :
        """)
        st.latex(r"S = \sum_{i=1}^{n} (y_i - ax_i - b)^2")
        
        st.markdown("**2. Calcul des coefficients** :")
        st.latex(r"a = \frac{\sum_{i=1}^{n} (x_i - \bar{x})(y_i - \bar{y})}{\sum_{i=1}^{n} (x_i - \bar{x})^2} = \frac{Cov(X,Y)}{Var(X)}")
        st.latex(r"b = \bar{y} - a\bar{x}")
        
        st.markdown("**3. Coefficient de détermination** :")
        st.latex(r"R^2 = \frac{\sum_{i=1}^{n} (\hat{y_i} - \bar{y})^2}{\sum_{i=1}^{n} (y_i - \bar{y})^2} = r^2")
        
        st.markdown(f"""
        **4. Valeurs calculées** :
        - **a (pente)** = {slope:.6f}
        - **b (ordonnée)** = {intercept:.6f}  
        - **R²** = {r2:.6f}
        - **Corrélation r** = {corr_coef:.6f}
        """)

    # Guide d'utilisation
    st.info("""
    💡 **Guide d'utilisation pour présentation** :
    1. ✅ Le dataset est maintenant **local** - fonctionne sans Internet
    2. 🔧 Utilisez la sidebar pour changer les variables
    3. 📊 Activez/désactivez les options d'affichage  
    4. 👥 Explorez les **données groupées** par variable catégorielle
    5. 📚 Consultez les **concepts théoriques** pour comprendre les calculs
    """)


if __name__ == "__main__":
    main()