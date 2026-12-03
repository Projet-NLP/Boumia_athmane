import fitz
import unicodedata

doc = fitz.open("results/economy/نقد_الاقتصاد_السياسي_الجزء_الثاني_في_ظاهرة_النقود.pdf")

# méthode 1 : get_text("words")
page = doc[10]
words = page.get_text("words")
print("Nombre de mots :", len(words))
print("5 premiers :", [w[4] for w in words[:5]])

# méthode 2 : get_text("text")
text = page.get_text("text")
print("\nExtrait text :", repr(text[:200]))