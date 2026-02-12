#include <iostream>
#include "../include/ia.h"
using namespace std;

int main()
{
    int rep = 0;
    ia IA(784, 10, 5);
    cout << "train" << endl;
    IA.entrainement();
    cout << "test" << endl;
    IA.test(0);



    while(rep!=999)
    {
        cout << "Que voulez vous faire : " << endl;
        cout << "1 pour entrainer" << endl << "2 pour retester" << endl;
        cin>> rep;
        switch (rep)
        {
        case (1):
            IA.entrainement();
            break;
        case(2):
            IA.test();
            break;
        default:
            break;
        }
    }
}
