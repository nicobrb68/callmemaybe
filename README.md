input_tokens	Le point de départ.	C'est ta question traduite en codes (ex: [12, 45, 8]). On n'y touche plus une fois créée.


current_tokens	La mémoire vive.	C'est une copie de input_tokens qui grandit à chaque tour. On y ajoute le nouveau code que l'IA vient de trouver.


raw_logits	Le retour du SDK.	C'est le gros paquet de données brut que l'IA t'envoie (souvent trop complexe).

logits	Le tableau de scores.	C'est la version "propre" et simplifiée (NumPy) du paquet brut. C'est là-dedans qu'on fait le tri.

generated_text	Le résultat final.	C'est la phrase en clair (ex: {"prompt":...) que tu construis pour l'humain.

{
  "prompt": "What is the sum of 2 and 3?",
  "name": "fn_add_numbers",
  "arguments": {
    "a": 2,
    "b": 3
  }
}


 print(f"DEBUG TOKENS: {ia.encode('\"prompt\"')}")


 to do :
       regarder name_value_folllow