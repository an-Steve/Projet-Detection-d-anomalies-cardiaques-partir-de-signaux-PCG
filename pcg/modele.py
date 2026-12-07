"""Le réseau TC-ResNet8 et trois réseaux de comparaison (Rubin, Noman, Deng), tous sur la même entrée MFCC.

TC-ResNet8 est un réseau de convolutions 1D pensé pour l'audio embarqué. Les 13 MFCC sont les canaux
d'entrée et les filtres ne glissent que dans le temps, ce qui garde le réseau petit.

Entrée : (lot, 13, 75). Sortie : un score par fenêtre (plus il est haut, plus c'est anormal).
Les canaux passent de 10 à 15, 20 puis 30 (25 056 paramètres).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

CANAUX = (10, 15, 20, 30)
CANAUX_LONGS = (10, 15, 20, 30, 40, 50)  # pour les versions plus profondes : un bloc de plus = un palier de canaux de plus


class Bloc(nn.Module):
    """Bloc résiduel : deux convolutions plus un raccourci qui additionne l'entrée à la sortie.
    Avec residuel=False le raccourci est retiré (réseau « plat », pour mesurer ce qu'il apporte)."""

    def __init__(self, c_in, c_out, pas=2, residuel=True):
        super().__init__()
        self.residuel = residuel
        # chemin principal ; pas=2 sur la première convolution divise la durée par 2
        self.conv = nn.Sequential(
            nn.Conv1d(c_in, c_out, 9, pas, 4, bias=False), nn.BatchNorm1d(c_out), nn.ReLU(),
            nn.Conv1d(c_out, c_out, 9, 1, 4, bias=False), nn.BatchNorm1d(c_out))
        if residuel:
            # le raccourci (convolution de taille 1) remet l'entrée à la même forme que le chemin principal
            self.raccourci = nn.Sequential(nn.Conv1d(c_in, c_out, 1, pas, bias=False), nn.BatchNorm1d(c_out))

    def forward(self, x):
        y = self.conv(x)
        return torch.relu(y + self.raccourci(x)) if self.residuel else torch.relu(y)


class TCResNet(nn.Module):
    """Une convolution d'entrée, n_blocs blocs résiduels qui divisent chacun la durée par 2 (75 -> 38 -> 19 -> 10 -> 5 -> 3),
    moyenne sur le temps, puis une couche linéaire qui donne le score de la fenêtre.
    Nombre de couches de calcul = 2 * n_blocs + 2 (convolution d'entrée, deux par bloc, couche linéaire) : 3 blocs = 8 couches."""

    def __init__(self, n_blocs=3, residuel=True):
        super().__init__()
        c = CANAUX_LONGS[:n_blocs + 1]
        # première convolution : 13 MFCC -> 10 canaux
        self.entree = nn.Sequential(nn.Conv1d(13, c[0], 3, 1, 1, bias=False), nn.BatchNorm1d(c[0]), nn.ReLU())
        self.blocs = nn.Sequential(*[Bloc(c[i], c[i + 1], residuel=residuel) for i in range(n_blocs)])
        # couche finale : dernier nombre de canaux -> 1 score
        self.sortie = nn.Linear(c[-1], 1)

    def caracteristiques(self, x):
        # moyenne sur le temps : une valeur par canal
        return self.blocs(self.entree(x)).mean(dim=2)

    def forward(self, x):
        return self.sortie(self.caracteristiques(x)).squeeze(1)


class TCResNet8(TCResNet):
    """Le réseau livré : trois blocs, canaux 10 -> 15 -> 20 -> 30 (25 056 paramètres)."""

    def __init__(self):
        super().__init__(3)


class Rubin(nn.Module):
    """CNN 2D sur la carte MFCC (13 x 75 vue comme une image), dans l'esprit de Rubin et al. (2017) :
    deux convolutions 3x3 de 8 filtres, chacune suivie d'un max-pooling, puis une couche dense de 20 neurones avec dropout."""

    def __init__(self):
        super().__init__()
        def etage(c_in):
            return [nn.Conv2d(c_in, 8, 3, 1, 1, bias=False), nn.BatchNorm2d(8), nn.ReLU(), nn.MaxPool2d(2)]
        # 13 x 75 -> 6 x 37 -> 3 x 18
        self.corps = nn.Sequential(*etage(1), *etage(8), nn.Flatten(), nn.Linear(8 * 3 * 18, 20), nn.ReLU(), nn.Dropout(0.5))
        self.sortie = nn.Linear(20, 1)

    def forward(self, x):
        return self.sortie(self.corps(x.unsqueeze(1))).squeeze(1)


class Noman(nn.Module):
    """CNN 2D sur la carte MFCC, dans l'esprit de la branche 2D de Noman et al. (2019) : trois blocs convolution 3x3,
    normalisation, ReLU, max-pooling (16, 32 puis 64 filtres), moyenne globale, dropout, couche finale.
    Adapté à des fenêtres de 2,5 s (l'article travaille sur un battement)."""

    def __init__(self):
        super().__init__()
        def etage(c_in, c_out):
            return [nn.Conv2d(c_in, c_out, 3, 1, 1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(), nn.MaxPool2d(2)]
        self.corps = nn.Sequential(*etage(1, 16), *etage(16, 32), *etage(32, 64), nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                   nn.Dropout(0.3))
        self.sortie = nn.Linear(64, 1)

    def forward(self, x):
        return self.sortie(self.corps(x.unsqueeze(1))).squeeze(1)


class Deng(nn.Module):
    """CRNN sur les MFCC, dans l'esprit de Deng et al. (2020) : deux convolutions 2D (16 puis 32 filtres, pooling 2x2) qui
    extraient des caractéristiques locales, une LSTM bidirectionnelle (32 unités) qui suit leur évolution dans le temps,
    moyenne sur le temps puis couche finale."""

    def __init__(self):
        super().__init__()
        def etage(c_in, c_out):
            return [nn.Conv2d(c_in, c_out, 3, 1, 1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(), nn.MaxPool2d(2)]
        # 13 x 75 -> 6 x 37 -> 3 x 18 : 18 instants de 32 x 3 = 96 valeurs
        self.conv = nn.Sequential(*etage(1, 16), *etage(16, 32))
        self.lstm = nn.LSTM(32 * 3, 32, batch_first=True, bidirectional=True)
        self.sortie = nn.Linear(64, 1)

    def forward(self, x):
        x = self.conv(x.unsqueeze(1))                        # (lot, 32, 3, 18)
        x = x.flatten(1, 2).transpose(1, 2)                  # (lot, 18 instants, 96)
        return self.sortie(self.lstm(x)[0].mean(dim=1)).squeeze(1)


class Attention(nn.Module):
    """Auto-attention à plusieurs têtes (une seule couche de projection pour q, k, v)."""

    def __init__(self, dim, tetes):
        super().__init__()
        self.tetes = tetes
        self.qkv, self.proj = nn.Linear(dim, 3 * dim), nn.Linear(dim, dim)

    def forward(self, x):
        n, t, d = x.shape
        q, k, v = self.qkv(x).view(n, t, 3, self.tetes, d // self.tetes).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(n, t, d)
        return self.proj(y)


class Transformeur(nn.Module):
    """Petit transformeur : la carte 13 x 75 est coupée en 15 morceaux de 5 instants (65 valeurs), projetés en 32 dimensions,
    puis deux couches d'attention (4 têtes) avec réseau dense de 64 neurones, moyenne sur les morceaux et couche finale."""

    def __init__(self, dim=32, couches=2, tetes=4, morceau=5):
        super().__init__()
        self.morceau = morceau
        n = 75 // morceau
        self.embed = nn.Linear(13 * morceau, dim)
        self.position = nn.Parameter(torch.zeros(1, n, dim))
        self.couches = nn.ModuleList()
        for _ in range(couches):
            self.couches.append(nn.ModuleDict(dict(
                n1=nn.LayerNorm(dim), att=Attention(dim, tetes), n2=nn.LayerNorm(dim),
                ffn=nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, dim)))))
        self.fin = nn.LayerNorm(dim)
        self.sortie = nn.Linear(dim, 1)

    def forward(self, x):
        n = x.shape[0]
        x = x.view(n, 13, -1, self.morceau).permute(0, 2, 1, 3).reshape(n, -1, 13 * self.morceau)  # (lot, 15, 65)
        x = self.embed(x) + self.position
        for c in self.couches:
            x = x + c["att"](c["n1"](x))
            x = x + c["ffn"](c["n2"](x))
        return self.sortie(self.fin(x).mean(dim=1)).squeeze(1)


class GRU(nn.Module):
    """Réseau récurrent : une GRU de 32 unités à deux couches lit les 75 instants (13 MFCC chacun), moyenne sur le temps, couche finale."""

    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(13, 32, num_layers=2, batch_first=True)
        self.sortie = nn.Linear(32, 1)

    def forward(self, x):
        return self.sortie(self.gru(x.transpose(1, 2))[0].mean(dim=1)).squeeze(1)


class MLP(nn.Module):
    """Perceptron : la carte 13 x 75 aplatie (975 valeurs), deux couches cachées de 24 neurones. Aucune notion de temps."""

    def __init__(self):
        super().__init__()
        self.corps = nn.Sequential(nn.Flatten(), nn.Linear(975, 24), nn.BatchNorm1d(24), nn.ReLU(), nn.Dropout(0.3),
                                   nn.Linear(24, 24), nn.BatchNorm1d(24), nn.ReLU())
        self.sortie = nn.Linear(24, 1)

    def forward(self, x):
        return self.sortie(self.corps(x)).squeeze(1)


RESEAUX_BASE = {"tcresnet8": TCResNet8, "rubin": Rubin, "noman": Noman, "deng": Deng}  # les quatre réseaux de la comparaison principale
RESEAUX = dict(RESEAUX_BASE)  # tous les réseaux entraînables (complété ci-dessous)
# profondeur : même famille, de 1 à 5 blocs (4 à 12 couches) ; cnn1d = TC-ResNet8 sans raccourcis
PROFONDEUR = {f"tcresnet{2 * n + 2}": (lambda n=n: TCResNet(n)) for n in (1, 2, 4, 5)}
# autres familles de réseaux : perceptron, convolutions 1D sans raccourcis, récurrent, attention
FAMILLES = {"mlp": MLP, "cnn1d": lambda: TCResNet(3, residuel=False), "gru": GRU, "transformeur": Transformeur}
RESEAUX.update(PROFONDEUR)
RESEAUX.update(FAMILLES)


def compter(modele):
    """Renvoie (nombre de paramètres, nombre de MACs) pour une fenêtre. Les MACs comptent les convolutions, la LSTM et
    les couches linéaires ; la normalisation (BatchNorm) et les activations sont ignorées."""
    macs = []

    def hook(m, entree, sortie):
        if isinstance(m, nn.Conv1d):
            # sortie : (lot, canaux, instants)
            macs.append(sortie.shape[1] * sortie.shape[2] * m.in_channels * m.kernel_size[0])
        elif isinstance(m, nn.Conv2d):
            # sortie : (lot, canaux, hauteur, largeur)
            macs.append(sortie[0].numel() * m.in_channels * m.kernel_size[0] * m.kernel_size[1])
        elif isinstance(m, nn.LSTM):
            # 4 portes, par instant et par sens : entrée -> porte et état caché -> porte
            sens = 2 if m.bidirectional else 1
            macs.append(entree[0].shape[1] * sens * 4 * m.hidden_size * (m.input_size + m.hidden_size))
        elif isinstance(m, nn.GRU):
            # 3 portes, par instant, par couche : entrée -> porte et état caché -> porte
            h = m.hidden_size
            macs.append(entree[0].shape[1] * sum(3 * h * ((m.input_size if i == 0 else h) + h) for i in range(m.num_layers)))
        elif isinstance(m, Attention):
            # produits q.k et attention.v : 2 * instants^2 * dimension (les projections sont des couches linéaires comptées à part)
            t, d = entree[0].shape[1], entree[0].shape[2]
            macs.append(2 * t * t * d)
        else:
            # couche linéaire appliquée à chaque instant s'il y en a plusieurs (transformeur)
            macs.append(sortie.numel() // m.out_features * m.in_features * m.out_features)

    hooks = [m.register_forward_hook(hook) for m in modele.modules()
             if isinstance(m, (nn.Conv1d, nn.Conv2d, nn.LSTM, nn.GRU, nn.Linear, Attention))]
    modele.eval()
    with torch.no_grad():
        modele(torch.zeros(1, 13, 75, device=next(modele.parameters()).device))  # une fenêtre vide suffit pour compter
    for h in hooks:
        h.remove()
    return sum(p.numel() for p in modele.parameters()), sum(macs)


if __name__ == "__main__":
    for nom, reseau in RESEAUX.items():
        p, m = compter(reseau())
        print(f"{nom:10s} {p:7d} paramètres, {m / 1e6:.2f} M MACs par fenêtre")
