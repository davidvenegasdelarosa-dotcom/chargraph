#include <stdio.h>
#include <time.h>
#include <stdlib.h>
#define APRENDIZAJE 0.01 //Tasa de aprendizaje: marca el ritmo de aprendizaje

//Funciones auxiliares para inicializar en 0 la libreta de contexto, tanto en la cpu  como en la gpu
void inicializarLibreta(float * libreta) for(int i = 0; i < 32*64; i++) libreta[i] = 0.0f;

__device__ void reiniciarEntradaSalida(float * entrada, float * salida);
__device__ void reiniciarRecurrente(float * recurrente);

__global__ void reiniciarGradientes(float * entrada, float * salida, float * recurrrente){
	reiniciarEntradaSalida(entrada, salida);
	reiniciarRecurrente(recurrente);
}

__device__ void reiniciarEntradaSalida(float * entrada, float * salida){
	int hilo = threadIdx.x;
	int bloque = blockIdx.x;
	if(bloque * 256 + hilo < 256*64) entrada[bloque*256+hilo] = salida[bloque*256+hilo] = 0.0f;
}

__device__ void reiniciarRecurrente(float * recurrente){
	int hilo = threadIdx.x;
	int bloque = blockIdx.x;
	if(bloque * 64 + hilo < 64*64) recurrente[bloque*64+hilo] = 0.0f;
}

__global__ void inicializarLibreta(float * libreta){
	int hilo = threadIdx.x;
	int bloque = blockIdx.x;
	libreta[bloque*1024 + hilo] = 0.0f;
}

__global__ void obtenerLogits(float * logits, float * salida, float * libreta, unsigned char caso){
	int i =  threadIdx.x;
	float sumatorio = 0;
	for(int indice = 0; indice < 64; indice++) sumatorio += salida[i*64 + indice] * libreta[i*64 + indice];
	logits[caso*256 + i] = sumatorio;
}

__global__ void  actualizarLibreta(float * libreta, float * entrada, float * recurrente, unsigned char semilla, unsigned char caso){
	int i = threadIdx.x;
	float auxiliar = 0.0f;
	for(int j = 0; j < 64; j++) auxiliar += recurrente[i*64 + j] * libreta[caso*64 + j];
	libreta[(caso+1)*64 + i] = __tanhf(entrada[semilla*64 + i] + auxiliar); //Pasamos al siguiente cuerpo de 64 flotantes 
}

//Kerner cuda para entrenar el modelo rnn, basicamente corregir los posibles errores producidos durante el entrenamiento
__global__ void entrenarRNN(unsigned char * real, float * entrada, float * salida, float * recurrente, float * libreta, float * logits, float * gradEntrada, float * gradSalida, float * gradRecurrente){
	unsigned char i = threadIdx.x;
	__shared__ float diferencia[32*256]; //Contiene el porcentaje de acierto / error
	__shared__ float  delta[64*2]; //Error calculado de la libreta en el paso t y t+1 (por eso es 2 veces 64 en lugar de solo 64)
	for(unsigned char indice = 0; indice < 32; indice++) diferencia[indice*256 + i] = (real[indice] == i) ? logits[indice*256 + i] - 1.0f : logits[indice*256 + i]; //Comprobamos que el hilo actual sea el caracter correcto
	//Gradiente de la matriz salida
	float sumatorioSalida = 0.0f;
	for(unsigned char indice = 0; indice < 32; indice++) sumatorioSalida += diferencia[indice * 256 + i] * libreta[];
}

//funcion auxiliar para obtener el caracter mas probable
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
			return 1;
		} 

		fread(arrayLibro, 1, tamano, libro);
		fclose(libro);


		float libreta[32*64]; //Para recordar el contexto de lo analizado anteriormente
		float entrada[256*64]; //Caracteres con ascii, cada una tiene su propia libreta
		float logits[32*256]; //Contendra la probabilidad de prediccion de cada caracter ascii en cada una de las predicciones
		float recurrente[64*64]; //Este array propagara la informacion antigua de la libreta a la nueva
		float salida[256*64]; //proyecta la libreta  de  64 flotantes a las 256 letras posibles
		unsigned char prediccion[32]; //Contendra la prediccion de los siguientes 32 caracteres
		unsigned char real[32]; // Contendra los caracteres reales a comparar con la predicciones
		unsigned char semilla = 0;

		
		//IMPORTANTE: Debemos saltarnos algun tipo de cabecera del fichero
		float * dLibreta;
		float * dEntrada;
		float * dLogits;
		float * dRecurrente;
		float * dSalida;
		float * gradEntrada;
		float * gradSalida;
		float * gradRecurrente;
		unsigned char * dPrediccion;
		unsigned char * dLibro;
		unsigned char * dReal;

		
		cudaMalloc((void**)&dLibreta, 32*64*sizeof(float));
		cudaMalloc((void**)&dEntrada, 256*64*sizeof(float));
		cudaMalloc((void**)&dLogits, 32*256*sizeof(float));
		cudaMalloc((void**)&dRecurrente, 64*64*sizeof(float));
		cudaMalloc((void**)&dSalida, 256*64*sizeof(float));
		cudaMalloc((void**)&dLibro, tamano*sizeof(unsigned char));
		cudaMalloc((void**)&dPrediccion, 32*sizeof(unsigned char));
		cudaMalloc((void**)&dReal, 32*sizeof(unsigned char));
		cudaMalloc((void**)&gradEntrada, 256*64*sizeof(float));
		cudaMalloc((void**)&gradSalida, 256*64*sizeof(float));
		cudaMalloc((void**)&gradRecurrente, 64*64*sizeof(float));
		
		//Inicializamos cada una de las variables
		inicializarLibreta(libreta); //Usamos una funcion auxiliar ya que usaremos esta funcion mas adelante de nuevo
	       	for(int i = 0; i < 256*64; i++) entrada[i] = ((float)rand()/RAND_MAX) * 0.2f - 0.1f;
		for(int i = 0; i < 256*64; i++) salida[i] = ((float)rand()/RAND_MAX) * 0.2f - 0.1f;
		for(int i = 0; i < 32*256; i++) logits[i] = 0; //No es necesario, pero para eliminar basura la inicializamos
		for(int i = 0; i < 64*64; i++) recurrente[i] = ((float)rand()/RAND_MAX) * 0.2f - 0.1f;

		//Copiamos todos los valores a la gpu
		inicializarLibreta<<<2, 1024>>>(dLibreta);
		reiniciarGradientes<<<64, 256>>>(gradEntrada, gradSalida, gradRecurrente);
		cudaMemcpy(dEntrada, entrada, 256*64*sizeof(float), cudaMemcpyHostToDevice);
		cudaMemcpy(dLogits, logits, 32*256*sizeof(float), cudaMemcpyHostToDevice);
		cudaMemcpy(dRecurrente, recurrente, 64*64*sizeof(float), cudaMemcpyHostToDevice);
		cudaMemcpy(dSalida, salida, 256*64*sizeof(float), cudaMemcpyHostToDevice);
		cudaMemcpy(dLibro, arrayLibro, tamano*sizeof(unsigned char), cudaMemcpyHostToDevice);

		//Usaremos una ventana de 32 elementos para evitar llamar al kernel de cuda para cada caracter, y asi hacer una llamada por cada 32 caracteres
		unsigned char window = 32;
		unsigned char locate = 1; //Lo usaremos para indicar cuanto debemos sumar al puntero del libro
		
		int i = 0;
		while(i < tamano){
			unsigned char j = 0;
			semilla = arrayLibro[i];
			while(j < 32){ //Recorremos un bucle para rellenar la ventana de 32 predicciones
				actualizarLibreta<<<1, 64>>>(dLibreta, dEntrada, dRecurrente, semilla, j); //La semilla en este caso sera el siguiente de la secuencia de 32 caracteres que hayamos hecho anteriormente, en el caso base sera simplemente la posicion 0 
				obtenerLogits<<<1, 256>>>(dLogits, dSalida, dLibreta, j); //Lanzamos un bloque de 256 hilos, uno por cada elemento ascii, usamos una variable para sobreescribir solamente el caso correspondiente
				real[j] = semilla = arrayLibro[locate +j]; //Guardamos el caracter real que estamos intentando predecir en ese momento
				j++;
			}
			cudaMemcpy(dReal, real, 32*sizeof(unsigned char), cudaMemcpyHostToDevice);
			//cudaMemcpy(dPrediccion, prediccion, 32*sizeof(unsigned char), cudaMemcpyHostToDevice); No es necesario el array de prediccion para el entrenamiento

			//entrenarRNN<<<>>>(dReal, dEntrada, dSalida, dRecurrente, dLibreta, gradEntrada, gradSalida, gradRecurrente);

			//Debemos de volver a poner en 0 la libreta, ya que el contexto actual sobre el que entrenamos nuestro modelo se vuelve nulo
			inicializarLibreta(libreta);
			inicializarLibreta<<<2, 1024>>>(dLibreta);
			reiniciarGradientes<<<64, 256>>>(gradEntrada, gradSalida, gradRecurrente);
			i += 32;
			locate += 32;
		}
	}

	return 0;
}
