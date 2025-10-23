def main():
    import streamlit as st
    import pandas as pd
    import seaborn as sns
    import matplotlib.pyplot as plt
    from scipy.stats import pearsonr, spearmanr
    import scipy.stats as stats_scipy
    import numpy as np
    from sklearn.linear_model import LinearRegression
    from sklearn.metrics import r2_score

    # Configuration de la page
    st.set_page_config(
        page_title="Cours : Analyse Quantitative", 
        layout="wide",
        initial_sidebar_state="expanded"
    )

    # CSS personnalisé pour augmenter la taille du texte
    st.markdown("""
    <style>
    /* Augmenter la taille du texte principal */
    .main .block-container {
        font-size: 18px !important;
    }
    
    /* Augmenter la taille des titres */
    h1 {
        font-size: 3rem !important;
    }
    
    h2 {
        font-size: 2.5rem !important;
    }
    
    h3 {
        font-size: 2rem !important;
    }
    
    /* Augmenter la taille du texte dans la sidebar */
    .sidebar .sidebar-content {
        font-size: 16px !important;
    }
    
    /* Augmenter la taille des métriques */
    [data-testid="metric-container"] {
        font-size: 20px !important;
    }
    
    /* Augmenter la taille du texte des boutons */
    .stButton > button {
        font-size: 18px !important;
        padding: 0.75rem 1.5rem !important;
    }
    
    /* Augmenter la taille du texte dans les expanders */
    .streamlit-expanderHeader {
        font-size: 20px !important;
    }
    
    /* Augmenter la taille du texte des dataframes */
    .dataframe {
        font-size: 16px !important;
    }
    
    /* Augmenter la taille du texte dans les info/success/warning boxes */
    .stAlert {
        font-size: 18px !important;
    }
    
    /* Augmenter la taille du texte des selectbox et autres inputs */
    .stSelectbox label {
        font-size: 18px !important;
    }
    
    /* Augmenter l'espacement entre les lignes */
    .main .block-container {
        line-height: 1.8 !important;
    }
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

    # En-tête du cours
    st.title("📚 Cours : Analyse des Relations entre Variables Quantitatives")
    st.markdown("""
    ### 🎯 Objectifs d'apprentissage :
    À la fin de ce cours, vous saurez :
    - Visualiser la relation entre deux variables quantitatives
    - Calculer et interpréter la covariance
    - Calculer et interpréter la corrélation 
    - Ajuster une droite de régression et l'interpréter
    """)

    # Sidebar pour la navigation du cours
    st.sidebar.title("📖 Navigation du Cours")
    
    # Sélection des variables (une seule fois)
    st.sidebar.header("🔧 Variables d'étude")
    numeric_vars = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
    
    var1 = st.sidebar.selectbox("Variable X", numeric_vars, index=0, key="var1")
    var2 = st.sidebar.selectbox("Variable Y", numeric_vars, index=1 if len(numeric_vars) > 1 else 0, key="var2")
    
    # Nettoyage des données
    df_clean = df[[var1, var2]].dropna()
    
    # Menu de navigation par étapes
    etapes = [
        "📊 Étape 1 : Découverte des Données",
        "📈 Étape 2 : Visualisation", 
        "🔢 Étape 3 : Covariance",
        "📊 Étape 4 : Corrélation",
        "📉 Étape 5 : Régression Linéaire"
    ]
    
    etape_selectionnee = st.sidebar.radio("Choisissez votre étape :", etapes)
    
    # Indicateur de progression
    progress = (etapes.index(etape_selectionnee) + 1) / len(etapes)
    st.sidebar.progress(progress)
    st.sidebar.write(f"Progression : {progress*100:.0f}%")

    # ============= ÉTAPE 1 : DÉCOUVERTE DES DONNÉES =============
    if etape_selectionnee == etapes[0]:
        st.header("📊 Étape 1 : Découverte des Données")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.subheader("🍽️ Le Dataset Tips")
            st.write("""
            Nous travaillons avec le dataset **Tips**, qui contient 244 observations 
            de notes de restaurant. C'est un exemple parfait pour comprendre les 
            relations entre variables quantitatives.
            """)
            
            # Affichage des premières lignes
            st.write("**Aperçu des données :**")
            st.dataframe(df_clean.head(10), use_container_width=True)
            
            # Statistiques descriptives
            st.write("**Statistiques descriptives :**")
            
            # Créer un tableau avec les noms en français
            desc_stats = df_clean.describe().round(2)
            
            # Traduire les index en français
            desc_stats_fr = desc_stats.copy()
            desc_stats_fr.index = [
                'Nombre',
                'Moyenne', 
                'Écart-type',
                'Minimum',
                '1er quartile (25%)',
                'Médiane (50%)',
                '3ème quartile (75%)',
                'Maximum'
            ]
            
            st.dataframe(desc_stats_fr, use_container_width=True)
        
        with col2:
            st.subheader("📋 Variables sélectionnées")
            st.info(f"""
            **Variable X** : {var1}
            **Variable Y** : {var2}
            
            **Observations** : {len(df_clean)}
            **Valeurs manquantes** : {df.isnull().sum().sum()}
            """)
            
            # Histogrammes des variables
            st.write("**Distributions :**")
            
            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6, 8))
            
            ax1.hist(df_clean[var1], bins=15, alpha=0.7, color='steelblue', edgecolor='black')
            ax1.set_title(f'Distribution de {var1}')
            ax1.set_xlabel(var1)
            ax1.set_ylabel('Fréquence')
            ax1.grid(True, alpha=0.3)
            
            ax2.hist(df_clean[var2], bins=15, alpha=0.7, color='orange', edgecolor='black')
            ax2.set_title(f'Distribution de {var2}')
            ax2.set_xlabel(var2)
            ax2.set_ylabel('Fréquence')
            ax2.grid(True, alpha=0.3)
            
            plt.tight_layout()
            st.pyplot(fig)
        
        st.info("💡 **Prochaine étape** : Nous allons visualiser la relation entre ces deux variables avec un nuage de points.")

    # ============= ÉTAPE 2 : VISUALISATION =============
    elif etape_selectionnee == etapes[1]:
        st.header("📈 Étape 2 : Visualisation de la Relation")
        
        st.write("""
        ### 🎯 Pourquoi visualiser ?
        Avant de calculer des statistiques, il est **essentiel** de visualiser les données :
        - Détecter des patterns visuels
        - Identifier des valeurs aberrantes
        - Comprendre la nature de la relation (linéaire, non-linéaire, etc.)
        """)
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.subheader(f"🔍 Nuage de Points : {var1} vs {var2}")
            

            
            # Création du graphique
            fig, ax = plt.subplots(figsize=(10, 6))
            
            # Nuage de points
            ax.scatter(df_clean[var1], df_clean[var2], alpha=0.7, s=60, color='steelblue', edgecolor='white', linewidth=0.5)
            
            
            ax.set_xlabel(var1, fontsize=12)
            ax.set_ylabel(var2, fontsize=12)
            ax.set_title(f'Relation entre {var1} et {var2}', fontsize=14, fontweight='bold')
            ax.grid(True, alpha=0.3)
            
            st.pyplot(fig)
        
        with col2:
            st.subheader("👁️ Que voit-on ?")
            
          
  
            
          
            
            st.write(f"""
           
            
        
            
            **Que cela signifie** ?
            """)
            
          
     
            
            # Questions pour la réflexion
            st.info(f"""
            🤔 **Questions à se poser** :
                    
            -Quand {var1} augmente, {var2} tend à augmenter aussi ?
            - Les points suivent-ils une tendance claire ?
            - La relation semble-t-elle linéaire ?
            """)
        
        st.info("💡 **Prochaine étape** : Nous allons quantifier cette relation avec la covariance.")

    # ============= ÉTAPE 3 : COVARIANCE =============
    elif etape_selectionnee == etapes[2]:
        st.header("🔢 Étape 3 : La Covariance")
        
        st.write("""
        ### 📖 Qu'est-ce que la covariance ?
        La **covariance** mesure comment deux variables varient **ensemble**. 
        C'est notre première mesure quantitative de la relation entre X et Y.
        """)
        
        # Calcul de la covariance
        covariance = np.cov(df_clean[var1], df_clean[var2])[0, 1]
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("📊 Formule et Calcul")
            
            st.latex(r"Cov(X,Y) = \frac{1}{n} \sum_{i=1}^{n}(x_i - \bar{x})(y_i - \bar{y})")
            
            st.write("**En français** :")
            st.write("""
            1. Pour chaque point, on calcule l'écart à la moyenne pour X et Y
            2. On multiplie ces deux écarts
            3. On fait la moyenne de tous ces produits
            """)
            
            # Affichage du résultat
            st.metric("🔢 Covariance", f"{covariance:.4f}")
            
            # Interprétation
            if covariance > 0:
                st.success("✅ **Covariance positive** : Les variables tendent à augmenter ensemble")
            elif covariance < 0:
                st.error("❌ **Covariance négative** : Quand l'une augmente, l'autre diminue")
            else:
                st.info("ℹ️ **Covariance nulle** : Pas de relation linéaire")
        
        with col2:
            st.subheader("⚠️ Problème de la Covariance")
            
            st.write("""
            La covariance a un **gros défaut** : elle dépend des unités !
            
            **Exemple** :
            - Si on mesure les distances en km → covariance = 50
            - Si on mesure en mètres → covariance = 50 000 !
            
            **Conséquence** : On ne peut pas comparer les covariances entre différents datasets.
            """)
            
            # Illustration avec les unités
            mean_x = df_clean[var1].mean()
            mean_y = df_clean[var2].mean()
            
            st.write("**Calcul détaillé pour nos données** :")
            st.write(f"- Moyenne {var1} : {mean_x:.2f}")
            st.write(f"- Moyenne {var2} : {mean_y:.2f}")
            
            # Montrer quelques calculs
            st.write("**Premiers calculs** :")
            for i in range(3):
                x_val = df_clean[var1].iloc[i]
                y_val = df_clean[var2].iloc[i]
                ecart_x = x_val - mean_x
                ecart_y = y_val - mean_y
                produit = ecart_x * ecart_y
                st.write(f"Point {i+1}: ({x_val:.2f} - {mean_x:.2f}) × ({y_val:.2f} - {mean_y:.2f}) = {produit:.2f}")
        
        st.warning("""
        🚨 **Limitation importante** : La covariance est difficile à interpréter car elle dépend des unités.
        C'est pourquoi nous avons besoin de la **corrélation** !
        """)
        
        st.info("💡 **Prochaine étape** : Nous allons normaliser la covariance pour obtenir la corrélation.")

    # ============= ÉTAPE 4 : CORRÉLATION =============
    elif etape_selectionnee == etapes[3]:
        st.header("📊 Étape 4 : La Corrélation")
        
        st.write("""
        ### 🎯 Solution au problème de la covariance
        La **corrélation** = covariance **normalisée** par les écarts-types.
        
        **Avantages** :
        - ✅ Toujours entre -1 et +1
        - ✅ Sans unité → comparable
        - ✅ Facile à interpréter
        """)
        
        # Calculs
        covariance = np.cov(df_clean[var1], df_clean[var2])[0, 1]
        std_x = df_clean[var1].std()
        std_y = df_clean[var2].std()
        correlation_manual = covariance / (std_x * std_y)
        correlation_scipy, p_value = pearsonr(df_clean[var1], df_clean[var2])
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("🧮 Calcul de la Corrélation")
            
            st.latex(r"r = \frac{Cov(X,Y)}{\sigma_X \times \sigma_Y}")
            
            st.write("**Avec nos données** :")
            st.latex(f"r = \\frac{{{covariance:.3f}}}{{{std_x:.3f} \\times {std_y:.3f}}} = {correlation_manual:.4f}")
            
            # Métriques
            col_met1, col_met2 = st.columns(2)
            with col_met1:
                st.metric("🔢 Covariance", f"{covariance:.3f}")
                st.metric("📊 Écart-type X", f"{std_x:.3f}")
            with col_met2:
                st.metric("📈 Corrélation", f"{correlation_scipy:.4f}")
                st.metric("📊 Écart-type Y", f"{std_y:.3f}")
            
            # Vérification
            st.success(f"✅ Vérification : calcul manuel = {correlation_manual:.4f}")
        
        with col2:
            st.subheader("📈 Interprétation")
            
            # Guide d'interprétation visuel
            corr_val = abs(correlation_scipy)
            if corr_val <= 1 and corr_val >= 0.87:
                interpretation = "Parfaite"
                color = "🟢"
                emoji = "💪"
            elif corr_val >= 0.75 and corr_val < 0.87:
                interpretation = "Forte"
                color = "🟢"
                emoji = "👍"
            elif corr_val >= 0.5 and corr_val < 0.75:
                interpretation = "Moyenne"
                color = "🟡"
                emoji = "👌"
            elif corr_val >= 0.1 and corr_val < 0.5:
                interpretation = "Faible"
                color = "🟠"
                emoji = "🤏"
            else:
                interpretation = "Null"
                color = "🔴"
                emoji = "😐"
            
            direction = "positive" if correlation_scipy > 0 else "négative"
            
            st.write(f"""
            {color} {emoji} **Corrélation {interpretation}**
            
            **Direction** : {direction}
            **Valeur** : {correlation_scipy:.4f}
            """)
            
            # Échelle de corrélation
            st.write("**Échelle d'interprétation** :")
            st.write("""
            - **Près de 1.0** : Très forte 💪
            - **Près de 0.87** : Forte 👍
            - **Près de 0.75** : Moyenne 👌
            - **Près de 0.5** : Faible 🤏
            - **Près de 0** : Nulle 😐
            """)
            
            # Test de significativité
            st.subheader("🧪 Test de Significativité")
            st.subheader("Coefficient de corrélation de Pearson")
            # Explication détaillée du test p
            st.write("""
            ### 📖 Qu'est-ce que le test de significativité ?
            
            Le test statistique nous aide à répondre à la question cruciale :
            **"Cette corrélation est-elle réelle ou due au hasard ?"**
            """)
            
            # Les hypothèses
            st.write("### 🎯 Les hypothèses")
            col_h1, col_h2 = st.columns(2)
            
            with col_h1:
                st.error("""
                **H₀ (Hypothèse nulle)**
                - Il n'y a PAS de corrélation
                - ρ (rho) = 0
                - La relation observée est due au hasard
                """)
            
            with col_h2:
                st.success("""
                **H₁ (Hypothèse alternative)**
                - Il Y A une corrélation
                - ρ (rho) ≠ 0  
                - La relation est réelle
                """)
            
            # Explication de la valeur p
            st.write("### 🔢 La valeur p expliquée")
            
            # Affichage intelligent de la valeur p dans l'explication
            if p_value == 0.0:
                p_display = "< 1e-15"
                cases_per_1000 = "< 0.001"
            elif p_value < 1e-10:
                p_display = f"{p_value:.2e}"
                cases_per_1000 = f"{p_value*1000:.3f}"
            else:
                p_display = f"{p_value:.6f}"
                cases_per_1000 = f"{p_value*1000:.1f}"
            
            st.write(f"""
            **Valeur p observée : {p_display}**
            
            **Définition** : La valeur p est la probabilité d'observer une corrélation 
            au moins aussi forte que celle observée ({correlation_scipy:.3f}), 
            **SI** il n'y avait vraiment aucune corrélation dans la population.
            
            **En d'autres termes** : Si on répétait cette étude 1000 fois dans un monde 
            où il n'y a vraiment aucune corrélation, on observerait une corrélation 
            aussi forte dans seulement {cases_per_1000} cas sur 1000.
            """)
            
            # Cas spécial pour p = 0
            if p_value == 0.0 or p_value < 1e-15:
                st.warning("""
                ⚠️ **Valeur p = 0 ?** 
                
                Quand la valeur p apparaît comme 0, cela signifie qu'elle est plus petite 
                que la précision de calcul de l'ordinateur (< 1e-15). 
                
                **En pratique** : La corrélation est si forte que la probabilité 
                que ce soit dû au hasard est **pratiquement nulle**.
                """)

            # Comment calcule-t-on la valeur p ?
            st.write("### 🧮 Comment calcule-t-on la valeur p ?")
            
            n = len(df_clean)
            
            st.write(f"""
            Pour calculer la valeur p, on utilise un **tableau statistique** avec :
            
            - **Degrés de liberté (ddl)** : n - 2 = {n} - 2 = {n-2}
            - **Niveau de signification α** : 0.05 (généralement)
            - **Test bilatéral** : car nous testons ρ ≠ 0
            
            Le tableau nous donne la valeur critique pour comparer avec notre corrélation observée.
            """)

            # Seuils de décision
            st.write("### ⚖️ Seuils de décision")
            
            decision_data = {
                "Seuil α": ["0.001", "0.01", "0.05", "0.10"],
                "Signification": ["Très forte", "Forte", "Modérée", "Faible"],
                "Décision si p < α": ["Rejeter H₀", "Rejeter H₀", "Rejeter H₀", "Rejeter H₀"],
                "Confiance": ["99.9%", "99%", "95%", "90%"]
            }
            
            st.dataframe(pd.DataFrame(decision_data), use_container_width=True)
            
            # Décision pour nos données
            st.write("### 🎯 Décision pour nos données")
            
            if p_value < 0.001:
                st.success(f"""
                ✅ **Très significatif** (p = {p_value:.6f} < 0.001)
                
                **Conclusion** : Nous rejetons H₀ avec une confiance de 99.9%.
                Il est **extrêmement probable** que la corrélation soit réelle.
                **Risque d'erreur** : < 0.1%
                """)
            elif p_value < 0.01:
                st.success(f"""
                ✅ **Significatif** (p = {p_value:.6f} < 0.01)
                
                **Conclusion** : Nous rejetons H₀ avec une confiance de 99%.
                Il est **très probable** que la corrélation soit réelle.
                **Risque d'erreur** : < 1%
                """)
            elif p_value < 0.05:
                st.warning(f"""
                ⚠️ **Peu significatif** (p = {p_value:.6f} < 0.05)
                
                **Conclusion** : Nous rejetons H₀ avec une confiance de 95%.
                Il est **probable** que la corrélation soit réelle.
                **Risque d'erreur** : < 5%
                """)
            else:
                st.error(f"""
                ❌ **Non significatif** (p = {p_value:.6f} ≥ 0.05)
                
                **Conclusion** : Nous ne pouvons PAS rejeter H₀.
                La corrélation pourrait être due au hasard.
                **Risque d'erreur** : ≥ 5%
                """)
            
            # Erreurs possibles
            st.write("### ⚠️ Erreurs possibles")
            col_err1, col_err2 = st.columns(2)
            
            with col_err1:
                st.error("""
                **Erreur de Type I (α)**
                - Rejeter H₀ quand elle est vraie
                - "Fausse alerte"
                - Voir une corrélation qui n'existe pas
                - Probabilité = valeur p
                """)
            
            with col_err2:
                st.warning("""
                **Erreur de Type II (β)**
                - Accepter H₀ quand elle est fausse
                - "Manquer une vraie corrélation"
                - Ne pas voir une corrélation qui existe
                - Dépend de la taille de l'échantillon
                """)
            
            # Note importante
            st.info(f"""
            💡 **Note importante** : 
            
            Avec n = {len(df_clean)} observations, nous avons une bonne puissance statistique
            pour détecter une corrélation réelle si elle existe.
            """)
            
            # Affichage intelligent de la valeur p
            if p_value == 0.0:
                st.write("**Valeur p exacte** : < 1e-15 (extrêmement petite)")
                st.write("**Explication** : La corrélation est si forte que la probabilité que ce soit dû au hasard est pratiquement nulle.")
            elif p_value < 1e-10:
                st.write(f"**Valeur p exacte** : {p_value:.2e} (très petite)")
            else:
                st.write(f"**Valeur p exacte** : {p_value:.12f}")
        
        st.info("💡 **Prochaine étape** : Nous allons ajuster une droite de régression pour prédire Y à partir de X.")

    # ============= ÉTAPE 5 : RÉGRESSION LINÉAIRE =============
    elif etape_selectionnee == etapes[4]:
        st.header("📉 Étape 5 : Régression Linéaire")
        
        st.write("""
        ### 🎯 Objectif de la régression
        Maintenant que nous savons que X et Y sont corrélés, pouvons-nous **prédire** Y à partir de X ?
        
        La régression linéaire trouve la **meilleure droite** qui passe au plus près de tous les points.
        """)
        
        # Calculs de régression
        X = df_clean[var1].values.reshape(-1, 1)
        y = df_clean[var2].values
        model = LinearRegression()
        model.fit(X, y)
        y_pred = model.predict(X)
        r2 = r2_score(y, y_pred)
        
        slope = model.coef_[0]
        intercept = model.intercept_
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.subheader("📈 Droite de Régression")
            
            # Graphique avec droite de régression
            fig, ax = plt.subplots(figsize=(10, 6))
            
            # Points originaux
            ax.scatter(df_clean[var1], df_clean[var2], alpha=0.6, s=50, color='steelblue', label='Données observées')
            
            # Droite de régression
            ax.plot(df_clean[var1], y_pred, color='red', linewidth=2, label=f'Droite de régression')
            
            # Quelques résidus pour illustrer
            sample_indices = np.random.choice(len(df_clean), 10, replace=False)
            for i in sample_indices:
                ax.plot([df_clean[var1].iloc[i], df_clean[var1].iloc[i]], 
                       [df_clean[var2].iloc[i], y_pred[i]], 
                       'gray', linestyle='--', alpha=0.5, linewidth=1)
            
            ax.set_xlabel(var1, fontsize=12)
            ax.set_ylabel(var2, fontsize=12)
            ax.set_title('Régression Linéaire : Méthode des Moindres Carrés', fontsize=14, fontweight='bold')
            ax.legend()
            ax.grid(True, alpha=0.3)
            
            st.pyplot(fig)
            
            st.write("**Les lignes grises** montrent les écarts (résidus) entre les points observés et la droite.")
        
        with col2:
            st.subheader("📊 Équation de la Droite")
            
            st.latex(f"Y = {slope:.3f} \\times X + {intercept:.3f}")
            
            st.write("**Interprétation** :")
            st.write(f"- **Pente** : {slope:.3f}")
            if slope > 0:
                st.success(f"  ↗️ Pour +1 unité de {var1}, {var2} augmente de {slope:.3f}")
            else:
                st.warning(f"  ↘️ Pour +1 unité de {var1}, {var2} diminue de {abs(slope):.3f}")
            
            st.write(f"- **Ordonnée** : {intercept:.3f}")
            st.write(f"  📍 Valeur de {var2} quand {var1} = 0")
            
            # Coefficient de détermination
            st.metric("📊 R² (coefficient de détermination)", f"{r2:.4f}")
            
            st.write(f"""
            **R² = {r2:.1%}** signifie :
            
            ✅ {r2:.1%} de la variation de {var2} est expliquée par {var1}
            
            ❓ {(1-r2):.1%} reste inexpliquée (autres facteurs)
            """)
            
            # Prédiction exemple
            st.subheader("🔮 Exemple de Prédiction")
            exemple_x = st.number_input(f"Valeur de {var1} :", 
                                      value=float(df_clean[var1].mean()),
                                      min_value=float(df_clean[var1].min()),
                                      max_value=float(df_clean[var1].max()))
            
            prediction = slope * exemple_x + intercept
            st.write(f"**Prédiction** : {var2} = {prediction:.2f}")
        
        # Méthode des moindres carrés
        st.subheader("🎯 Méthode des Moindres Carrés")
        
        st.write("""
        ### 📊 Principe simple
        
        La méthode trouve la droite qui minimise les écarts au carré entre 
        les points observés et la droite.
        """)
        
        col3, col4 = st.columns(2)
        
        with col3:
            st.write("### 🧮 Formules")
            
            # Calculs avec la bonne formule
            covariance = np.cov(df_clean[var1], df_clean[var2])[0, 1]
            variance_x = np.var(df_clean[var1], ddof=1)
            slope_formula = covariance / variance_x
            intercept_formula = df_clean[var2].mean() - slope_formula * df_clean[var1].mean()
            
            st.write("**Pente** :")
            st.latex(r"a = \frac{Cov(X,Y)}{Var(X)}")
            
            st.write("**Ordonnée à l'origine** :")
            st.latex(r"b = \bar{Y} - a\bar{X}")
            
            st.write(f"**Calcul** :")
            st.write(f"- a = {covariance:.3f} / {variance_x:.3f} = {slope_formula:.3f}")
            st.write(f"- b = {df_clean[var2].mean():.3f} - {slope_formula:.3f} × {df_clean[var1].mean():.3f} = {intercept_formula:.3f}")
            
        with col4:
            st.write("### ✅ Avantages")
            
            st.write("""
            - **Solution unique** : Une seule droite optimale
            - **Minimise l'erreur** : Somme des carrés minimale
            - **Calculable** : Formules mathématiques simples
            """)
            
            # Vérification
            st.success(f"✅ Vérification : a = {slope:.3f}, b = {intercept:.3f}")

    # Résumé et navigation
    st.markdown("---")
    
    # Boutons de navigation
    col_nav1, col_nav2, col_nav3 = st.columns([1, 2, 1])
    
    with col_nav1:
        current_index = etapes.index(etape_selectionnee)
        if current_index > 0:
            if st.button("⬅️ Étape Précédente"):
                st.rerun()
    
    with col_nav3:
        if current_index < len(etapes) - 1:
            if st.button("Étape Suivante ➡️"):
                st.rerun()
    
    with col_nav2:
        if current_index == len(etapes) - 1:
            st.success("🎉 **Félicitations !** Vous avez terminé le cours !")


if __name__ == "__main__":
    main()