import streamlit as st
import joblib
import pandas as pd

# Charger le modèle
model = joblib.load("model_tumeur.joblib")

# Configuration de l'application
st.set_page_config(
    page_title="Diagnostic Cancer du Sein",
    layout="wide",
    page_icon="🧬"
)

# En-tête
st.title("Prédiction de Diagnostic du Cancer")
st.markdown("""
Cette application utilise l'intelligence artificielle pour prédire si une tumeur est **Bénigne** ou **Maligne**
à partir des caractéristiques de cellules. Remplissez les mesures ci-dessous et cliquez sur Prédire.
""")

# Sidebar pour les inputs
st.sidebar.header("Caractéristiques de la tumeur")


# Fonction pour les inputs avec number_input
def get_user_input():
    radius_mean = st.sidebar.number_input('Rayon moyen', min_value=6.0, max_value=50.0, value=15.0, step=0.1)
    concavity_mean = st.sidebar.number_input('Concavité moyenne', min_value=0.0, max_value=5.0, value=0.1, step=0.01)

    # Création d'un DataFrame
    user_data = {
        'radius_mean': radius_mean,
        'concavity_mean': concavity_mean
    }
    return pd.DataFrame(user_data, index=[0])


# Récupération des inputs
user_input = get_user_input()

# Affichage des paramètres
st.subheader("Paramètres saisis")
st.write(user_input)

# Prédiction
if st.button('Prédire le Diagnostic'):
    try:
        prediction = model.predict(user_input)
        prediction_proba = model.predict_proba(user_input)

        st.subheader("Résultat de la prédiction")

        # Vérifier comment le modèle encode les classes
        if hasattr(model, 'classes_'):
            # Le modèle utilise 0 pour Benign et 1 pour Malignant
            if prediction[0] == 1:  # Malignant
                st.error("**Résultat : Malignant** (Cancéreux)")
                st.warning("⚠️ Consultation médicale recommandée")
            else:  # Benign
                st.success("**Résultat : Benign** (Non cancéreux)")
        else:
            # Fallback si on ne peut pas vérifier les classes
            if prediction[0] == 1 or str(prediction[0]).lower() == 'malignant':
                st.error("**Résultat : Malignant** (Cancéreux)")
                st.warning("⚠️ Consultation médicale recommandée")
            else:
                st.success("**Résultat : Benign** (Non cancéreux)")

        st.subheader("Probabilités de prédiction")

        # Afficher les probabilités (classe 0: Benign, classe 1: Malignant)
        benign_prob = prediction_proba[0][0] * 100
        malignant_prob = prediction_proba[0][1] * 100

        st.write(f"Probabilité Benign: {benign_prob:.2f}%")
        st.write(f"Probabilité Malignant: {malignant_prob:.2f}%")

        # Diagramme de probabilité
        prob_df = pd.DataFrame({
            'Diagnostic': ['Benign', 'Malignant'],
            'Probabilité': [benign_prob / 100, malignant_prob / 100]  # Conversion en fraction pour le graphique
        })
        st.bar_chart(prob_df.set_index('Diagnostic'))

    except Exception as e:
        st.error(f"Une erreur s'est produite lors de la prédiction: {str(e)}")
        st.info(
            "Vérifiez que votre modèle est correctement formaté et qu'il attend les mêmes caractéristiques que celles saisies.")

# Footer
st.markdown("---")
st.caption("Application de diagnostic développée avec Streamlit | Données: Wisconsin Breast Cancer Dataset")