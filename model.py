import numpy as np
import scipy.special


class NeuralNetwork:
    def __init__(self):
        self.wih = np.load("wih.npy")
        self.who = np.load("who.npy")
        self.activation_function = lambda x: scipy.special.expit(x)
    def predict(self,inputs_list):
        inputs = np.array(inputs_list,ndmin=2).T
        
        hidden_inputs = np.dot(self.wih,inputs)
        hidden_outputs = self.activation_function(hidden_inputs)
        final_inputs = np.dot(self.who,hidden_outputs)
        final_outputs = self.activation_function(final_inputs)
        return int(np.argmax(final_outputs))