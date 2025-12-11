
Inference of CNN network is just a operation of convolution over two matrices.
Deep CNN is the same but in a for loop.
This means that they can be easily implemented in C++ for preformence at inference.

Not every pipeline is bootlenecked by model inference. 
This is typically the case for large input data and frequent calls - like real time video analysis.
So, although tree based algorithms are also easy to implement in C++, there is no need for it as most of the 
computation goes with pre and post procesing either way, so it wouldn't mater.




*in python we boost performance it with it with GPU, in C++



Training of the CNN, preparing data, validation and related stuff is 