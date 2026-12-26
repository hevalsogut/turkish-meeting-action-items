"""The only person names the generator may use: a fixed list of invented full names.

Common first names, each paired with an invented surname, so no combination is a real public
figure (a free mix of common first names and surnames produced "Emine Erdoğan" in the trial).
Speakers are introduced by full name or by first name only; the few people the speakers may
mention (third parties) come from the same list. `PUBLIC_FIGURES` is a safety net for the code
check: distinctive surnames of well-known people that must never appear in a transcript.
"""

from __future__ import annotations

TR_FULL_NAMES = (
    "Ayşe Akyamaç", "Mehmet Serindere", "Fatma Gümüştaş", "Mustafa Yelkenoğlu", "Emine Taşbelen",
    "Ahmet Kırçiçek", "Hatice Çınaraltı", "Ali Dereboyu", "Zeynep Ayçiçekli", "Hüseyin Bulutlar",
    "Elif Karapınarlı", "Haluk Yazıcıgil", "Merve Kuşadalı", "İbrahim Erguvanlı", "Büşra Tepeören",
    "Murat Sedirli", "Esra Mavisu", "Ömer Ilgınlı", "Seda Çamtepe", "Emre Göksulu",
    "Gizem Altınyaprak", "Oğuz Kayalıdere", "Tuğba Yıldızova", "Serkan Söğütlü", "Derya Durusu",
    "Kemal Aksöğüt", "Aslı Gökdereli", "Cem Pınarbaşılı", "Pınar Akyamaç", "Barış Serindere",
    "Gül Gümüştaş", "Volkan Yelkenoğlu", "Nur Taşbelen", "Onur Kırçiçek", "Ebru Çınaraltı",
    "Kaan Dereboyu", "Sibel Ayçiçekli", "Tolga Bulutlar", "İrem Karapınarlı", "Baran Yazıcıgil",
    "Ceren Kuşadalı", "Umut Erguvanlı", "Melike Tepeören", "Can Sedirli", "Gökhan Mavisu",
    "Yasemin Ilgınlı", "Erkan Çamtepe", "Dilek Göksulu", "Furkan Altınyaprak", "Şule Kayalıdere",
    "Levent Yıldızova", "Özlem Söğütlü", "Sinan Durusu", "Bahar Aksöğüt", "Koray Gökdereli",
    "Nazlı Pınarbaşılı", "Selim Akyamaç", "Hande Serindere", "Tuncay Gümüştaş", "Ece Yelkenoğlu",
    "Yiğit Taşbelen", "Gülşen Kırçiçek", "Batuhan Çınaraltı", "Çağla Dereboyu", "Mert Ayçiçekli",
    "Sevgi Bulutlar", "Arda Karapınarlı", "Leyla Yazıcıgil", "Doğan Kuşadalı", "Şeyma Erguvanlı",
    "Rıza Tepeören", "Gülay Sedirli", "Taner Mavisu", "Defne Ilgınlı", "Okan Çamtepe",
)

EN_FULL_NAMES = (
    "James Ashcombe", "Emma Brightwell", "Oliver Dunmore", "Sophie Everley", "Daniel Fairbank",
    "Grace Greyling", "Liam Hartwell", "Chloe Kestrell", "Noah Larkfield", "Hannah Northcott",
    "Ethan Oakhurst", "Lucy Pemberly", "Ryan Quillfeather", "Megan Ravensley", "Adam Thistlewood",
    "Olivia Underhill", "Ben Wexley", "Amelia Ashcombe", "Sam Brightwell", "Priya Dunmore",
    "Raj Everley", "Anna Fairbank", "Marco Greyling", "Sara Hartwell", "Tom Kestrell",
    "Nina Larkfield", "Lukas Northcott", "Maria Oakhurst", "David Pemberly", "Julia Quillfeather",
    "Kevin Ravensley", "Laura Thistlewood", "Chris Underhill", "Elena Wexley", "Mark Ashcombe",
    "Isabel Brightwell",
)

# Distinctive surnames (normalised: Turkish lowercase, no apostrophes) of well-known people.
PUBLIC_FIGURES = frozenset(
    """
    erdoğan atatürk inönü özal demirel ecevit menderes kılıçdaroğlu imamoğlu davutoğlu babacan
    bahçeli akşener gül yıldırım soylu fidan şimşek albayrak tarkan aksu gencebay kıvanç ilıcalı
    trump biden obama clinton musk zuckerberg bezos putin merkel macron sunak starmer
    """.split()
) - {"gül", "yıldırım", "şimşek"}  # also ordinary words / common surnames: not on their own


def first_name(full: str) -> str:
    return full.split()[0]
