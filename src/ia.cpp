#include "../include/ia.h"
const string imagef="train-images.idx3-ubyte";
const string labelf="train-labels.idx1-ubyte";
const string imageE="t10k-images.idx3-ubyte";
const string labelE="t10k-labels.idx1-ubyte";
ia::ia(int nbentree, int nbsortie, int nbcouchecachee)
{
    _neurone.resize(nbcouchecachee + 2);
    _liaison.resize(nbcouchecachee + 1);

    _neurone[0].resize(nbentree);
    _neurone.back().resize(nbsortie);

    int taillePrecedente = nbentree;

    for(int i=0; i<=nbcouchecachee; i++)
    {
        int tailleActuelle;

        // Calcule taille de la couche destination
        if(i == nbcouchecachee)  // dernière liaison → vers sortie
        {
            tailleActuelle = nbsortie;
        }
        else  // liaisons vers couches cachées
        {
            tailleActuelle = (taillePrecedente + nbsortie) / 2;
            _neurone[i+1].resize(tailleActuelle);
        }

        // Initialise liaison
        _liaison[i].resize(tailleActuelle);  // lignes = neurones destination

        for(int j=0; j<tailleActuelle; j++)
        {
            _liaison[i][j].resize(taillePrecedente);  // colonnes = neurones source
        }

        randomiser(_liaison[i]);

        taillePrecedente = tailleActuelle;
    }
}

void ia::entrainement()
{
    // mnist chargement
    vector<vector<float>> image=load_mnist_images(imagef);
    vector<int> labels=load_mnist_labels(labelf);
    // pour eviter les warning de comparaison de taille de vecteur car long long int
    int nombreimage=image.size(),nbcouche=_neurone.size(), tailleCouche,nbLiaison;
    float valeurneurone,lr=0.01;
    vector<float> reponse,deltaS; // vecteur de sortie attendu
    for(int img=0; img<nombreimage; img++)
    {
        if(img % 100 == 0)
        cout << "Image " << img << "/" << nombreimage << endl;

        reponse=sortie(labels[img]);
        for(int i=0; i<784; i++) // charge image pour couche1
        {
            _neurone[0][i]=image[img][i];
        }

        for (int i=1; i<nbcouche; i++)
        {
            tailleCouche=_neurone[i].size();
            for(int j=0; j<tailleCouche; j++)
            {
                valeurneurone=0;
                nbLiaison=_liaison[i-1][j].size();
                for(int k=0; k<nbLiaison; k++)
                {
                    valeurneurone+=_liaison[i-1][j][k]*_neurone[i-1][k];
                }
                if(i==nbcouche-1)
                    _neurone[i][j]=Sigmoid(valeurneurone);
                else
                    _neurone[i][j]=ReLU(valeurneurone);
            }
        }
        backPropDerniereCouche(reponse,_neurone[nbcouche-1],_neurone[nbcouche-2],_liaison[nbcouche-2],lr);
        vector<vector<float>> tousDeltas(nbcouche);
        tousDeltas[nbcouche-1] = delta(reponse, _neurone[nbcouche-1], true);
        for(int i=nbcouche-2; i>=1; i--)  // couches cachées (de la fin vers le début)
        {
            tailleCouche = _neurone[i].size();  // nb neurones dans couche i
            tousDeltas[i].resize(tailleCouche);
            // Pour chaque neurone j de la couche i
            for(int j=0; j<tailleCouche; j++)
            {
                float blame_total = 0;  // blâme reçu des neurones suivants
                int tailleSuivante = _neurone[i+1].size();  // nb neurones couche i+1

                // Pour chaque neurone m de la couche suivante (i+1)
                for(int m=0; m<tailleSuivante; m++)
                {
                    // _liaison[i][m][j] = poids de neurone j (couche i) → neurone m (couche i+1)
                    // tousDeltas[i+1][m] = combien neurone m est coupable
                    // Produit = combien neurone m blâme neurone j
                    blame_total += tousDeltas[i+1][m] * _liaison[i][m][j];
                }

                // Multiplie par capacité à changer (ReLUPrime pour couches cachées)
                // ReLUPrime(_neurone[i][j]) = 1 si actif, 0 si inactif
                tousDeltas[i][j] = blame_total * ReLUPrime(_neurone[i][j]);
            }
        }
        for(int i=nbcouche-1; i>0; i--)  // pour chaque liaison
        {
            tailleCouche = _neurone[i].size();

            for(int j=0; j<tailleCouche; j++)  // pour chaque neurone
            {
                descenteGradient(_liaison[i-1][j],tousDeltas[i][j],_neurone[i-1],lr);
            }
        }
    }
}
void ia::test(int nbtest)
{
    vector<vector<float>> image=load_mnist_images(imageE);
    vector<int> label=load_mnist_labels(labelE);
    int nombreimage=image.size(),tailleNeurone;
    if (nbtest==0 or nbtest>nombreimage)
    {
        nbtest=nombreimage;
    }
    vector<float> reponse;
    int tailleCouche,nbLiaison,tailleSortie=_neurone.back().size(),nbBonneReponse=0,nbMauvaiseReponse=0;
    float valeurneurone,valMax=0;
    int nbcouche = _neurone.size();
     for(int img=0; img<nbtest; img++)
    {
        valMax=0;
        reponse=sortie(label[img]);
        for(int i=0; i<784; i++) // charge image pour couche1
        {
            _neurone[0][i]=image[img][i];
        }
        for (int i=1; i<nbcouche; i++)
        {
            tailleCouche=_neurone[i].size();
            for(int j=0; j<tailleCouche; j++)
            {
                valeurneurone=0;
                nbLiaison=_liaison[i-1][j].size();
                for(int k=0; k<nbLiaison; k++)
                {
                    valeurneurone+=_liaison[i-1][j][k]*_neurone[i-1][k];
                }
                if(i==nbcouche-1)
                    _neurone[i][j]=Sigmoid(valeurneurone);
                else
                    _neurone[i][j]=ReLU(valeurneurone);
            }
        }

        for (int i=0;i<tailleSortie;i++)
        {
            tailleNeurone=_neurone.size()-1;
            if (_neurone[tailleNeurone][i]>_neurone[tailleNeurone][valMax])
            {
                valMax=i;
            }
        }
    if (valMax==label[img])
    {
        nbBonneReponse+=1;
    }
    else
    {
        nbMauvaiseReponse+=1;
    }
    }
    cout << "Le nombre de bonne reponse est de : " << nbBonneReponse << endl;
    cout << "Le nombre de mauvaise reponse est de : " << nbMauvaiseReponse << endl;
    cout << "----- Stat complete -----" << endl;
    cout << "Precision : " << (nbBonneReponse/nbMauvaiseReponse)*100<<"%" << endl;
    cout << "Taux de correcte : " << nbBonneReponse/(nbMauvaiseReponse+nbBonneReponse) << endl;
    cout << "Taux de faux : " << nbMauvaiseReponse/(nbMauvaiseReponse+nbBonneReponse) << endl;
}
