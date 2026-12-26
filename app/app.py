"""Démo web : tri automatique des réclamations clients.

Lancement, depuis la racine du projet :
    .venv\\Scripts\\python.exe app\\app.py
puis ouvrir http://127.0.0.1:7860
"""

import os
import sys
from pathlib import Path

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")  # pas de statistiques envoyées à Gradio
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import gradio as gr

from predict import load_bilstm, load_classic, predict

# Textes inventés, sans nom d'entreprise : le modèle doit s'appuyer sur le problème décrit
EXAMPLES = {
    "Recouvrement": (
        "A collection agency keeps calling me at work about a debt that is not mine. I asked them twice in writing "
        "to send me proof of the debt, but they never answered. They call five times a day and even threatened "
        "to contact my employer."),
    "Rapport de crédit": (
        "There is an account on my credit report that I never opened. I disputed it with the credit bureau three "
        "times and sent a copy of my police report for identity theft, but the wrong information is still there "
        "and my credit score dropped by 80 points."),
    "Frais bancaires": (
        "My bank charged me four overdraft fees of $35.00 in one day because they processed my largest check first. "
        "I had made a deposit the day before, but they put a hold on it. The branch manager refused to refund the "
        "fees on my checking account."),
    "Transfert d'argent": (
        "I sent $500.00 to my sister with a money transfer service and the money never arrived. The transaction "
        "shows as completed, but she was told there is nothing to pick up. Customer service keeps telling me to wait "
        "and will not give me a refund."),
    "Crédit immobilier": (
        "I applied for a loan modification on my mortgage six months ago and sent all the documents. The servicer "
        "keeps saying that paperwork is missing. Now I have received a foreclosure notice for my home, even though "
        "they told me my application was still under review."),
}


def fr(x, decimals=0):
    return f"{x:.{decimals}f}".replace(".", ",")


def percent(p):
    """Un modèle n'est jamais sûr à 100 % : on évite de l'afficher."""
    return "plus de 99 %" if p > 0.99 else f"{fr(100 * p)} %"


def analyze(text):
    try:
        r = predict(text)
    except ValueError as error:
        raise gr.Error(str(error))

    team = f"## Équipe proposée : {r['team']}\nProbabilité : {percent(r['probabilities'][r['team']])}"
    if r["bilstm_team"] == r["team"]:
        team += f"\n\n✅ **Second avis (réseau BiLSTM) : d'accord** (probabilité : {percent(r['bilstm_probability'])})."
    elif r["bilstm_team"]:
        team += (f"\n\n⚠️ **Second avis (réseau BiLSTM) : en désaccord.** Il propose {r['bilstm_team']} "
                 f"(probabilité : {percent(r['bilstm_probability'])}). Une personne devrait vérifier.")

    level = "🔴 Priorité haute" if r["high_priority"] else "🟢 Priorité normale"
    priority = (f"## {level}\nScore de compensation : **{fr(r['monetary_score'], 2)}** (priorité haute à partir de "
                f"{fr(r['threshold'], 2)}).\n\nCe score sert à classer les réclamations. Ce n'est pas la probabilité "
                "d'être indemnisé, et une réclamation de priorité normale doit aussi être lue.")
    top4 = dict(list(r["probabilities"].items())[:4])
    return team, priority, top4, [[term, fr(weight, 2)] for term, weight in r["terms"]]


with gr.Blocks(title="Tri automatique des réclamations") as demo:
    gr.Markdown("# Tri automatique des réclamations clients\n"
                "Collez une réclamation **en anglais** : le modèle propose l'équipe qui doit la traiter et sa priorité.")
    with gr.Row():
        with gr.Column():
            text = gr.Textbox(label="Réclamation (en anglais)", lines=9, placeholder="Describe the problem...")
            button = gr.Button("Analyser", variant="primary")
            gr.Examples([[t] for t in EXAMPLES.values()], inputs=text, example_labels=list(EXAMPLES), label="Exemples")
        with gr.Column():
            team_out = gr.Markdown("## Équipe proposée\nCliquez sur « Analyser ».")
            priority_out = gr.Markdown()
            label_out = gr.Label(label="Équipes les plus probables", num_top_classes=4)
            terms_out = gr.Dataframe(headers=["Mot ou expression", "Poids"], label="Pourquoi cette équipe ?",
                                     interactive=False)
            gr.Markdown("Les mots sont réduits à leur racine : *mortgag* pour *mortgage*.")
    gr.Markdown("---\n*Démonstrateur pédagogique, données CFPB 2015-2016. Les prédictions peuvent être fausses : "
                "environ 13 % des réclamations du jeu de test sont mal classées.*")
    button.click(analyze, inputs=text, outputs=[team_out, priority_out, label_out, terms_out])

if __name__ == "__main__":
    # Chargement avant l'ouverture : la première analyse est aussi rapide que les suivantes
    load_classic()
    load_bilstm()
    demo.launch()
