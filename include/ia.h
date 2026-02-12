#ifndef IA_H
#define IA_H
#include <vector>
#include <string>
#include "commandeentrainement.h"
using namespace std;
class ia
{
public:
    ia(int nbentree,int nbsortie,int nbcouchecachee);
    void entrainement();
    void test(int nbtest=0);
private:
    vector<vector<float>> _neurone;
    vector<vector<vector<float>>> _liaison;
};

#endif // IA_H
/*
_liaison[0]=liaison entre couche 0 et couche 1
_liaison[0][0]=liaison entre neurone couche 0 et neurone 0 de la couche 1
_liaison[0][0][1]= liaison entre neurone 1 couche 0 et neurone 0 de la couche 1
*/
