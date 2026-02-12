#include "../include/ia.h"
#include "../include/commandeentrainement.h"
#include <cmath>
#include <random>
int reverseInt(int i)
{
    uint32_t u = static_cast<uint32_t>(i);
    unsigned char c1 = u & 255;
    unsigned char c2 = (u >> 8) & 255;
    unsigned char c3 = (u >> 16) & 255;
    unsigned char c4 = (u >> 24) & 255;

    uint32_t result = ((uint32_t)c1 << 24) |
                      ((uint32_t)c2 << 16) |
                      ((uint32_t)c3 << 8)  |
                      (uint32_t)c4;

    return static_cast<int>(result);
}
vector<vector<float>> load_mnist_images(const string& file)
{

    ifstream f(file, ios::binary);

    int magic, n, rows, cols;

    f.read((char*)&magic, 4);
    magic = reverseInt(magic);

    f.read((char*)&n, 4);
    n = reverseInt(n);


    f.read((char*)&rows, 4);
    rows = reverseInt(rows);


    f.read((char*)&cols, 4);
    cols = reverseInt(cols);
    cout << "Magic: " << magic << endl;
    cout << "Nombre d'images: " << n << endl;
    cout << "Rows: " << rows << endl;
    cout << "Cols: " << cols << endl;
    cout << "Rows * cols: " << rows * cols << endl;
    vector<vector<unsigned char>> images(
                                   n, vector<unsigned char>(rows * cols)
                               );

    for (int i = 0; i < n; i++)
    {
        f.read((char*)images[i].data(), rows * cols);
    }
    int taille=images.size();
    vector<vector<float>> image(images.size(), vector<float>(784));
    for(int i=0; i<taille; i++)
    {
        for(int j=0; j<784; j++)
        {
            image[i][j]=images[i][j];
        }
    }
    return image;
}
vector<int> load_mnist_labels(const string& file)
{
    ifstream f(file, ios::binary);

    int magic, n;
    f.read((char*)&magic, 4);
    magic = reverseInt(magic);
    f.read((char*)&n, 4);
    n = reverseInt(n);

    vector<int> labels(n);

    for (int i = 0; i < n; i++)
    {
        unsigned char label;
        f.read((char*)&label, 1);
        labels[i] = label;
    }
    return labels;
}

void randomiser(vector<vector<float>>& liaison)
{
    int nbliaison1=liaison.size(),nbliaison2;
    for(int i=0; i<nbliaison1; i++)
    {
        nbliaison2=liaison[i].size();
        for(int j=0; j<nbliaison2; j++)
        {
            liaison[i][j] = ((rand() % 1000) / 1000.0f) - 0.5f;
        }
    }
}


float ReLU(float x)
{
    if (x<0)
    {
        return 0;
    }
    else
    {
        return x;
    }
}
float ReLUPrime(float x)
{
    if(x>0)
    {
        return 1.0;
    }
    else
    {
        return 0;
    }
}
float Sigmoid(float x)
{
    return 1.0/(1.0+exp(-x));
}
float SigmoidPrime(float x)
{
    return x*(1.0-x);
}

vector<float> delta(vector<float> sortieAttendu, vector<float> sortie, bool ok)
{
    vector<float> delta(sortie.size());
    int taille1=sortie.size();
    for (int i=0; i<taille1; i++) // boucle pour sortieobserve-sortie attendu
    {
        delta[i]=sortieAttendu[i]-sortie[i];
    }
    if (ok) // couche de sortie
    {
        for (int i=0; i<taille1; i++) // boucle pour sortieobserve-sortie attendu
        {
            delta[i]=delta[i]*SigmoidPrime(sortie[i]);
        }
    }
    else // couche Cachée
    {
        for (int i=0; i<taille1; i++)
        {
            delta[i]=delta[i]*ReLUPrime(sortie[i]);
        }
    }
    return delta;
}
vector<float> sortie(int reponse) // crée le vecteur de sorti attendu selon le label de l'image
{
    vector<float> rep(10);
    for(int i=0; i<10; i++)
    {
        if(i==reponse)
        {
            rep[i]=1;
        }
        else
        {
            rep[i]=0;
        }
    }
    return rep;
}
void descenteGradient(vector<float>& poids, float delta_j, const vector<float>& ancienNeurone, float lr= 0.1f)
{
    int taille=poids.size();
    for(int k=0; k<taille; k++)
    {
        poids[k] += lr * delta_j * ancienNeurone[k];  // -= descente !
    }
}
void backPropDerniereCouche(vector<float> sortieAttendu, vector<float> derniereCouche,vector<float> avantDerniereCouche, vector<vector<float>>& liaison, float lr)
{
    vector<float> deltaS(10);
    deltaS=delta(sortieAttendu,derniereCouche,true);
    for (int i=0; i<10; i++)
    {
        descenteGradient(liaison[i],deltaS[i],avantDerniereCouche,lr);
    }
}
