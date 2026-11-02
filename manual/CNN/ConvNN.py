import numpy as np 

class CNN:

    def __init__(
        self,
        input_shape=(64, 64, 3), # rozmiar wejscia
        conv_layers=[32, 64, 128], # liczba filtrow w warstwach konw
        kernel_size=3, # rozmiar filtra k x k
        pooling_size=2, # rozmiar poolingu z x z 
        activation="relu", # w aktywacji
        dense_layers=[256, 64], # liczba neuronow w warstwie klasyfikacyjnej 
        num_classes=10 # liczba neuronow na wyjsciu
    ):
        pass


    



    # Input data is K x K x 3 size, 3 to kanaly RGB
    # Filtr trz ma rozimar O x O x 3 
    # Potem nastepuje pooling po feature map, ktory jest inputem do kolejnej warstwy konwulucyjnej
    # Po z warstawch konwulucyjnych ostatni pooled feature map jest stakowany i uzywany jako wejscie do prostej sieci klasyfikacyjnej NN
