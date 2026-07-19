#include <stdio.h>
#include <time.h>
#include <stdlib.h>
#define APRENDIZAJE 0.01 //Tasa de aprendizaje: marca el ritmo de aprendizaje

int main(void){

	srand(time(NULL)); //Iniciamos la semilla para aleatoriedad
	FILE * libro = fopen("el_quijote.txt");

	if(libro != NULL){ //Definimos las variables en la cpu y gpu
		
		float libreta[64]; //Para recordar el contexto de lo analizado anteriormente
		float ascii[256*64]; //Caracteres con ascii, cada una tiene su propia libreta
		
		fclose(libro);
	}

	return 0;
}
