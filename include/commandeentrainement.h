#ifndef COMMANDEENTRAINEMENT_H
#define COMMANDEENTRAINEMENT_H
#include <vector>
#include <fstream>
#include <iostream>
using namespace std;
int reverseInt(int i);
vector<vector<float>> load_mnist_images(const string& file);
vector<int> load_mnist_labels(const string& file);
void randomiser(vector<vector<float>>& liaison);
float ReLU(float x);
float ReLUPrime(float x);
float Sigmoid(float x);
float SigmoidPrime(float x);
vector<float> delta(vector<float> sortieAttendu, vector<float> sortie, bool ok=false);
vector<float> sortie(int reponse);
void descenteGradient(vector<float>& poids, float delta_j, const vector<float>& ancienNeurone, float lr);
void backPropDerniereCouche(vector<float> sortieAttendu, vector<float> derniereCouche ,vector<float> avantDerniereCouche, vector<vector<float>>& liaison, float lr=0.1f);

#endif
