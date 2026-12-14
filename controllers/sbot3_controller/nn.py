import numpy as np

class NeuralNetwork:
    def __init__(self, genes, input_size=16, hidden_size=4, output_size=2):
        """
        Initializes a neural network with 16 input neurons, 4 hidden neurons, and 2 output neurons.
        
        Parameters:
        genes (numpy.ndarray): An array of bits with length 312.
        """
        if not isinstance(genes, np.ndarray):
            genes = np.array(genes, dtype=np.int8)
            
        if len(genes) != 312:
            raise ValueError("Bit string must have a length of 312")
        
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size

        # Convert bit string to floating-point numbers
        float_values = self._bits_to_floats(genes)
        
        # Assign weights and biases with correct shapes
        self.weights_input_hidden = float_values[:64].reshape((16, 4))
        self.bias_hidden = float_values[64:68].reshape((4,))
        self.weights_hidden_output = float_values[68:76].reshape((4, 2))
        self.bias_output = float_values[76:78].reshape((2,))

    def _bits_to_floats(self, bits):
        """
        Convert a numpy array of bits into floating-point numbers between -1 and 1.
        """
        # Reshape bits into groups of 4
        bits_reshaped = bits.reshape(-1, 4)
        
        # Convert each group of 4 bits to an integer (vectorized)
        powers = np.array([8, 4, 2, 1])
        integers = np.sum(bits_reshaped * powers, axis=1)
        
        # Scale to range [-1, 1]
        float_values = integers / 8.0 - 1
        
        return float_values

    def feedforward(self, inputs):
        """
        Perform feedforward propagation through the network.
        
        Parameters:
        inputs (numpy.ndarray): Input values, should be of length 16.
        
        Returns:
        numpy.ndarray: Output values between -1 and 1.
        """
        if not isinstance(inputs, np.ndarray):
            inputs = np.array(inputs)
            
        if len(inputs) != 16:
            raise ValueError("Input must have exactly 16 values")
        
        # Hidden layer
        hidden = np.tanh(np.dot(inputs, self.weights_input_hidden) + self.bias_hidden)
        
        # Output layer
        outputs = np.tanh(np.dot(hidden, self.weights_hidden_output) + self.bias_output)
        
        return outputs

# Example usage
# Generate a random bit array of length 312
"""genes = np.random.randint(0, 2, 312)

nn = NeuralNetwork(genes)
output = nn.feedforward(np.array([0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1]))
print(output)"""