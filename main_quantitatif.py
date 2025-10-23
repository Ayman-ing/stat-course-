def main():
    import streamlit as st
    import pandas as pd
    import seaborn as sns
    import matplotlib.pyplot as plt
    from scipy.stats import pearsonr, spearmanr
    import numpy as np
    from sklearn.linear_model import LinearRegression
    from sklearn.metrics import r2_score

    # Configuration de la page
    st.set_page_config(page_title="Analyse Quantitative", layout="wide")

    # CSS personnalisé pour augmenter la taille du texte
    st.markdown("""
    <style>
    /* Augmenter la taille du texte principal */
    .main .block-container {
        font-size: 18px !important;
        line-height: 1.8 !important;
    }
    
    /* Augmenter la taille des titres */
    h1 { font-size: 3rem !important; }
    h2 { font-size: 2.5rem !important; }
    h3 { font-size: 2rem !important; }
    
    /* Augmenter la taille du texte dans la sidebar */
    .sidebar .sidebar-content { font-size: 16px !important; }
    
    /* Augmenter la taille des métriques */
    [data-testid="metric-container"] { font-size: 20px !important; }
    
    /* Augmenter la taille du texte des boutons */
    .stButton > button {
        font-size: 18px !important;
        padding: 0.75rem 1.5rem !important;
    }
    
    /* Augmenter la taille du texte dans les expanders */
    .streamlit-expanderHeader { font-size: 20px !important; }
    
    /* Augmenter la taille du texte des dataframes */
    .dataframe { font-size: 16px !important; }
    
    /* Augmenter la taille du texte dans les alertes */
    .stAlert { font-size: 18px !important; }
    
    /* Augmenter la taille du texte des inputs */
    .stSelectbox label { font-size: 18px !important; }
    </style>
    """, unsafe_allow_html=True)

    # Chargement du dataset (caché pour performance)
    @st.cache_data
    def load_data():
        try:
            # Essayer de charger le fichier local d'abord
            return pd.read_csv('tips_dataset.csv')
        except FileNotFoundError:
            # Si pas de fichier local, télécharger depuis seaborn
            return sns.load_dataset('tips')

    df = load_data()

    # Titre de l'app
    st.title("📊 Analyse des Relations entre Variables Quantitatives")
    st.write("""
    Explorez les relations fonctionnelles, corrélations et indépendance entre variables quantitatives.
    **Dataset Tips** : 244 notes de restaurant avec montants, pourboires, etc.
    """)

    # Explication détaillée du dataset
    with st.expander("📖 À propos du Dataset Tips", expanded=False):
        st.markdown("""
        ## 🍽️ Dataset Tips - Données de Restaurant
        
        Ce dataset contient **244 observations** de notes de restaurant collectées par un serveur 
        sur plusieurs mois. Il est parfait pour étudier les relations entre variables quantitatives 
        dans un contexte réel.
        
        ### 📊 Variables disponibles :
        
        #### Variables Quantitatives :
        - **`total_bill`** : Montant total de l'addition (en dollars)
          - *Type* : Continue 
          - *Range* : 3.07$ - 50.81$
          - *Moyenne* : ~19.79$
          
        - **`tip`** : Montant du pourboire donné (en dollars)
          - *Type* : Continue
          - *Range* : 1.00$ - 10.00$
          - *Moyenne* : ~2.99$
          
        - **`size`** : Nombre de personnes à la table
          - *Type* : Discrète (entier)
          - *Range* : 1 - 6 personnes
          - *Mode* : 2 personnes (le plus fréquent)
        
        #### Variables Qualitatives (non utilisées dans cette analyse) :
        - **`sex`** : Genre du payeur (Male/Female)
        - **`smoker`** : Fumeur ou non (Yes/No)
        - **`day`** : Jour de la semaine (Thur, Fri, Sat, Sun)
        - **`time`** : Moment du repas (Lunch/Dinner)
        
        ### 🎯 Relations intéressantes à explorer :
        
        1. **`total_bill` vs `tip`** : 
           - Relation **positive forte** attendue
           - Question : Le pourboire est-il proportionnel à l'addition ?
           
        2. **`size` vs `total_bill`** :
           - Relation **positive** logique
           - Plus de personnes → addition plus élevée
           
        3. **`size` vs `tip`** :
           - Relation **moins évidente**
           - Les groupes plus grands donnent-ils de meilleurs pourboires ?
        
        ### 📈 Concepts statistiques illustrés :
        - **Corrélation linéaire** (Pearson)
        - **Corrélation de rang** (Spearman)
        - **Régression linéaire simple**
        - **Coefficient de détermination** (R²)
        - **Tests de significativité**
        - **Intervalles de confiance**
        """)

    # Aperçu rapide du dataset
    st.subheader("📋 Aperçu du Dataset")
    col_info1, col_info2 = st.columns(2)
    
    with col_info1:
        st.metric("Nombre d'observations", len(df))
        st.metric("Variables quantitatives", len(df.select_dtypes(include=['int64', 'float64']).columns))
        
    with col_info2:
        st.metric("Variables qualitatives", len(df.select_dtypes(include=['object', 'category']).columns))
        st.metric("Valeurs manquantes", df.isnull().sum().sum())

    # Statistiques descriptives rapides
    with st.expander("📊 Statistiques descriptives des variables quantitatives"):
        numeric_cols = df.select_dtypes(include=['int64', 'float64'])
        st.dataframe(numeric_cols.describe().round(2), use_container_width=True)
        
        # Histogrammes des variables quantitatives
        st.write("**Distribution des variables quantitatives :**")
        fig_hist, axes = plt.subplots(1, len(numeric_cols.columns), figsize=(15, 4))
        if len(numeric_cols.columns) == 1:
            axes = [axes]
        
        for i, col in enumerate(numeric_cols.columns):
            axes[i].hist(numeric_cols[col], bins=20, alpha=0.7, color='steelblue', edgecolor='black')
            axes[i].set_title(f'Distribution de {col}')
            axes[i].set_xlabel(col)
            axes[i].set_ylabel('Fréquence')
            axes[i].grid(True, alpha=0.3)
        
        plt.tight_layout()
        st.pyplot(fig_hist)

    # Sidebar pour sélection
    st.sidebar.header("🔧 Sélection des variables")
    
    # Seulement les variables numériques (quantitatives)
    numeric_vars = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
    
    if len(numeric_vars) < 2:
        st.error("Le dataset doit contenir au moins 2 variables quantitatives!")
        return
    
    var1 = st.sidebar.selectbox("Variable X (quantitative)", numeric_vars, index=0)
    var2 = st.sidebar.selectbox("Variable Y (quantitative)", numeric_vars, index=1 if len(numeric_vars) > 1 else 0)

    # Options d'analyse
    st.sidebar.header("🎯 Options d'analyse")
    show_regression = st.sidebar.checkbox("Droite de régression", value=True)
    show_confidence = st.sidebar.checkbox("Intervalle de confiance", value=False)
    correlation_type = st.sidebar.selectbox("Type de corrélation", ["Pearson", "Spearman"])

    # Nettoyage des données
    df_clean = df[[var1, var2]].dropna()
    
    if df_clean.empty:
        st.error("Aucune donnée disponible après suppression des valeurs manquantes!")
        return

    # Calculs statistiques
    if correlation_type == "Pearson":
        corr_coef, p_value = pearsonr(df_clean[var1], df_clean[var2])
        corr_method = "Pearson"
    else:
        corr_coef, p_value = spearmanr(df_clean[var1], df_clean[var2])
        corr_method = "Spearman"

    # Calcul de la covariance
    covariance = np.cov(df_clean[var1], df_clean[var2])[0, 1]
    
    # Écarts-types pour normaliser la covariance
    std_var1 = df_clean[var1].std()
    std_var2 = df_clean[var2].std()
    
    # Corrélation calculée manuellement (pour vérification)
    corr_manual = covariance / (std_var1 * std_var2)

    # Régression linéaire
    X = df_clean[var1].values.reshape(-1, 1)
    y = df_clean[var2].values
    model = LinearRegression()
    model.fit(X, y)
    y_pred = model.predict(X)
    r2 = r2_score(y, y_pred)

    # Layout en colonnes
    col1, col2 = st.columns([2, 1])

    with col1:
        st.subheader(f"🔍 Nuage de points : {var1} vs {var2}")
        
        # Création du graphique
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # Nuage de points
        ax.scatter(df_clean[var1], df_clean[var2], alpha=0.6, s=50, color='steelblue')
        
        # Droite de régression
        if show_regression:
            ax.plot(df_clean[var1], y_pred, color='red', linewidth=2, label=f'Régression (R² = {r2:.3f})')
            ax.legend()
        
        # Intervalle de confiance
        if show_confidence:
            from scipy import stats
            # Calcul de l'intervalle de confiance à 95%
            n = len(df_clean)
            t_val = stats.t.ppf(0.975, n-2)
            residuals = y - y_pred
            mse = np.mean(residuals**2)
            se = np.sqrt(mse * (1/n + (df_clean[var1] - np.mean(df_clean[var1]))**2 / np.sum((df_clean[var1] - np.mean(df_clean[var1]))**2)))
            ci = t_val * se
            
            sorted_indices = np.argsort(df_clean[var1])
            x_sorted = df_clean[var1].iloc[sorted_indices]
            y_pred_sorted = y_pred[sorted_indices]
            ci_sorted = ci.iloc[sorted_indices] if hasattr(ci, 'iloc') else ci[sorted_indices]
            
            ax.fill_between(x_sorted, y_pred_sorted - ci_sorted, y_pred_sorted + ci_sorted, 
                           alpha=0.2, color='red', label='IC 95%')
            ax.legend()
        
        ax.set_xlabel(var1)
        ax.set_ylabel(var2)
        ax.set_title(f'Relation entre {var1} et {var2}')
        ax.grid(True, alpha=0.3)
        
        st.pyplot(fig)

    with col2:
        st.subheader("📈 Statistiques")
        
        # Métriques principales
        st.metric("Nombre d'observations", len(df_clean))
        st.metric(f"Corrélation {corr_method}", f"{corr_coef:.4f}")
        st.metric("Covariance", f"{covariance:.4f}")
        st.metric("Coefficient R²", f"{r2:.4f}")
        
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

    # Section détaillée
    st.subheader("📊 Analyse détaillée")
    
    col3, col4 = st.columns(2)
    
    with col3:
        st.write("**Équation de régression :**")
        slope = model.coef_[0]
        intercept = model.intercept_
        st.latex(f"Y = {slope:.3f} \\times X + {intercept:.3f}")
        
        st.write("**Interprétation :**")
        if slope > 0:
            st.write(f"• Relation **positive** : quand {var1} augmente, {var2} tend à augmenter")
        else:
            st.write(f"• Relation **négative** : quand {var1} augmente, {var2} tend à diminuer")
        
        st.write(f"• Pour une augmentation d'1 unité de {var1}, {var2} varie de {slope:.3f} unités")
    
    with col4:
        st.write("**Tests d'hypothèses :**")
        st.write("- **H₀** : Pas de corrélation (ρ = 0)")
        st.write("- **H₁** : Corrélation existe (ρ ≠ 0)")
        
        if p_value < 0.05:
            st.success("✅ Rejet de H₀ : La corrélation est significative")
        else:
            st.warning("❌ Pas de rejet de H₀ : Corrélation non significative")
        
        st.write(f"**Valeur p** : {p_value:.6f}")

    # Section Covariance et Corrélation
    st.subheader("🔗 Covariance et Corrélation")
    
    col_cov1, col_cov2 = st.columns(2)
    
    with col_cov1:
        st.markdown("### 📊 Covariance")
        st.write(f"**Valeur** : {covariance:.4f}")
        st.write("""
        **Définition** : La covariance mesure comment deux variables varient ensemble.
        
        **Interprétation** :
        - **Positive** : Les variables augmentent ensemble
        - **Négative** : Quand l'une augmente, l'autre diminue  
        - **Proche de 0** : Pas de relation linéaire
        
        **Formule** :
        """)
        st.latex(r"Cov(X,Y) = \frac{1}{n-1} \sum_{i=1}^{n}(x_i - \bar{x})(y_i - \bar{y})")
        
        if covariance > 0:
            st.success("✅ Covariance positive : relation directe")
        elif covariance < 0:
            st.warning("⚠️ Covariance négative : relation inverse")
        else:
            st.info("ℹ️ Covariance nulle : pas de relation linéaire")
    
    with col_cov2:
        st.markdown("### 📈 Corrélation")
        st.write(f"**Valeur** : {corr_coef:.4f}")
        st.write(f"**Vérification** : {corr_manual:.4f} (calcul manuel)")
        st.write("""
        **Définition** : La corrélation est la covariance normalisée (entre -1 et 1).
        
        **Avantages vs covariance** :
        - **Sans unité** : comparable entre datasets
        - **Bornée** : toujours entre -1 et 1
        - **Plus facile à interpréter**
        
        **Formule** :
        """)
        st.latex(r"r = \frac{Cov(X,Y)}{\sigma_X \times \sigma_Y}")
        
        st.write("**Relation** :")
        st.latex(f"r = \\frac{{{covariance:.3f}}}{{{std_var1:.3f} \\times {std_var2:.3f}}} = {corr_manual:.4f}")

    # Statistiques descriptives
    st.subheader("📋 Statistiques descriptives")
    
    stats_df = pd.DataFrame({
        'Variable': [var1, var2],
        'Moyenne': [df_clean[var1].mean(), df_clean[var2].mean()],
        'Médiane': [df_clean[var1].median(), df_clean[var2].median()],
        'Écart-type': [df_clean[var1].std(), df_clean[var2].std()],
        'Min': [df_clean[var1].min(), df_clean[var2].min()],
        'Max': [df_clean[var1].max(), df_clean[var2].max()]
    })
    
    st.dataframe(stats_df.round(3), use_container_width=True)

    # Données brutes
    with st.expander("👀 Aperçu des données"):
        st.dataframe(df_clean.head(20))
        st.write(f"Variables disponibles : {', '.join(numeric_vars)}")

    # Guide d'interprétation des variables
    st.subheader("🔍 Guide d'interprétation des variables")
    
    col_guide1, col_guide2 = st.columns(2)
    
    with col_guide1:
        st.markdown("""
        ### 💰 total_bill (Addition totale)
        - **Définition** : Montant total payé pour le repas
        - **Unité** : Dollars américains ($)
        - **Interprétation** : Plus l'addition est élevée, plus le repas était copieux/cher
        - **Exemple** : 16.99$ = repas pour 2 personnes
        
        ### 💵 tip (Pourboire)
        - **Définition** : Montant du pourboire laissé au serveur
        - **Unité** : Dollars américains ($)
        - **Interprétation** : Généralement 15-20% de l'addition aux USA
        - **Exemple** : 3.50$ pour une addition de 20$
        """)
    
    with col_guide2:
        st.markdown("""
        ### 👥 size (Taille du groupe)
        - **Définition** : Nombre de personnes à la table
        - **Unité** : Nombre entier (1, 2, 3, ...)
        - **Interprétation** : Influence l'addition et potentiellement le pourboire
        - **Exemple** : size=4 = famille de 4 personnes
        
        ### 📈 Relations typiques attendues
        - **total_bill ↗️ tip ↗️** : Plus l'addition est élevée, plus le pourboire augmente
        - **size ↗️ total_bill ↗️** : Plus de personnes = addition plus élevée
        - **size ? tip** : Relation moins claire à explorer
        """)

    # Note méthodologique
    st.info("""
    💡 **Note méthodologique** : Ce dataset est parfait pour apprendre l'analyse de corrélation car :
    - Les variables sont continues (total_bill, tip) et discrètes (size)
    - Les relations sont intuitives et interprétables
    - La taille de l'échantillon (n=244) est suffisante pour des analyses statistiques fiables
    - Les données proviennent d'un contexte réel (restaurant)
    """)


if __name__ == "__main__":
    main()