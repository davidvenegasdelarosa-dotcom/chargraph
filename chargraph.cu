#include <stdio.h>
#include <time.h>
#include <stdlib.h>
#define APRENDIZAJE 0.01 //Tasa de aprendizaje: marca el ritmo de aprendizaje

//Funciones auxiliares para inicializar en 0 la libreta de contexto, tanto en la cpu  como en la gpu
void inicializarLibreta(float * libreta) for(int i = 0; i < 64; i++) libreta[i] = 0.0f;

__global__ void inicializarLibreta(float * libreta){
	int i = threadIdx.x;
	libreta[i] = 0.0f;
}

__global__ void obtenerLogits(float * logits, float * salida, float * libreta){
	int i =  threadIdx.x;
	int sumatorio = 0;
	for(int indice = 0; indice < 64; indice++) sumatorio += salida[i + indice] * libreta[indice];
	logits[i] = sumatorio;
}

__global__ void  actualizarLibreta(float * libreta, float * entrada, float * recurrente, unsigned char semilla){
	int i = threadIdx.x;
	float auxiliar = 0.0f;
	for(int j = 0; j < 64; j++) auxiliar += recurrente[i*64 + j] * libreta[j];
	libreta[i] = __tanhf(entrada[semilla] + auxiliar);
}


//funcion auxiliar para obtener el caracter mas probablauxiliar para obtener el caracter mas probablee
unsigned char maximo(float * logits){
	float aux = -2;
	int devolver = -1;
	for(int i = 0; i < 256; i++){
		if(aux < logits[i]){
			aux = logits[i];
			devolver = i;
		}
	}
	return devolver;
}

int main(void){

	srand(time(NULL)); //Iniciamos la semilla para aleatoriedad
	FILE * libro = fopen("el_quijote.txt", "rb");

	if(libro != NULL){
		
		//Averiguamos el tamaño del fichero antes de crear el array que lo contendra
		fseek(libro, 0, SEEK_END); //Nos movemos al final del fichero
		long tamano = ftell(libro);
		fseek(libro, 0, SEEK_SET);

		//Reservamos la memoria suficiente
		uint8_t * arrayLibro = (uint8_t*)malloc(tamano);

		if(arrayLibro==NULL){
			printf("Error asignando memoria ram");
			fclose(libro);
			return NULL;
		}

		float libreta[64]; //Para recordar el contexto de lo analizado anteriormente
		float entrada[256*64]; //Caracteres con ascii, cada una tiene su propia libreta
		float logits[256]; //Contendra la probabilidad de prediccion de cada caracter ascii
		float recurrente[64*64]; //Este array propagara la informacion antigua de la libreta a la nueva
		float salida[256*64]; //proyecta la libreta  de  64 flotantes a las 256 letras posibles
		unsigned char prediccion[32]; //Contendra la prediccion de los siguientes 32 caracteres

		
		//IMPORTANTE: Debemos saltarnos algun tipo de cabecera del fichero
		float * dLibreta;
		float * dEntrada;
		float * dLogits;
		float * dRecurrente;
		float * dSalida;
		unsigned char * dPrediccion;
		unsigned char * dLibro;
		
		cudaMalloc((void**)&dLibreta, 64*sizeof(float));
		cudaMalloc((void**)dEntrada, 256*64*sizeof(float));
		cudaMalloc((void**)dLogits, 256*sizeof(float));
		cudaMalloc((void**)dRecurrente, 64*64*sizeof(float));
		cudaMalloc((void**)dSalida, 256*64*sizeof(float));
		cudaMalloc((void**)dLibro, tamano*sizeof(unsigned char));
		cudaMalloc((void**)dPrediccion, 32*sizeof(unsigned char));
		
		//Inicializamos cada una de las variables
		inicializarLibreta(libreta); //Usamos una funcion auxiliar ya que usaremos esta funcion mas adelante de nuevo
	       	for(int i = 0; i < 256*64; i++) entrada[i] = ((float)rand()/RAND_MAX) * 0.2f - 0.1f;
		for(int i = 0; i < 256*64; i++) salida[i] = ((float)rand()/RAND_MAX) * 0.2f - 0.1f;
		for(int i = 0; i < 256; i++) logits[i] = 0; //No es necesario, pero para eliminar basura la inicializamos
		for(int i = 0; i < 64*64; i++) recurrente[i] = ((float)rand()/RAND_MAX) * 0.2f - 0.1f;

		//Copiamos todos los valores a la gpu
		inicializarLibreta<<<1, 64>>>(dLibreta);
		cudaMemcpy(dEntrada, entrada, 256*64*sizeof(float), cudaMemcpyHostToDevice);
		cudaMemcpy(dLogits, logits, 256*sizeof(float), cudaMemcpyHostToDevice);
		cudaMemcpy(dRecurrente, recurrente, 64*64*sizeof(float), cudaMemcpyHostToDevice);
		cudaMemcpy(dSalida, salida, 256*64*sizeof(float), cudaMemcpyHostToDevice);
		cudaMemcpy(dLibro, arrayLibro, tamano*sizeof(unsigned char), cudaMemcpyHostToDevice);

		//Usaremos una ventana de 32 elementos para evitar llamar al kernel de cuda para cada caracter, y asi hacer una llamada por cada 32 caracteres
		unsigned char window = 32;
		unsigned char locate = 0; //Lo usaremos para indicar cuanto debemos sumar al puntero del libro
		
		int i = 0;
		while(i < tamano){
			int j = 0;
			while(j < 32){
				actualizarLibreta<<<1, 64>>>(dLibreta, );
				obtenerLogits<<<1, 256>>>(dLogits, dSalida, dLibreta); //Lanzamos un bloque de 256 hilos, uno por cada elemento ascii
				cudaMemcpy(logits, dLogits, 256*sizeof(float), cudaMemcpyDeviceToHost);
				prediccion[j] = maximo(logits); //Obtenemos el caracter mas probable
				j++;
			}
			inicializarLibreta(libreta);
			inicializarLibreta<<<1, 64>>>(dLibreta);
			i += 32;
		}

		fclose(libro);
	}

	return 0;
}
