"""
Model Architecture for Attention U-Net Nerve Segmentation
Optimized for high Dice score with proper regularization to prevent overfitting
Based on: https://arxiv.org/abs/1804.03999
"""
import tensorflow as tf
from tensorflow.keras import layers, models, regularizers
from .config import (
    ENCODER_FILTERS, DECODER_FILTERS, BOTTLENECK_FILTERS,
    MODEL_DROPOUT_RATE, L2_REGULARIZATION
)


def attention_gate(g, s, inter_shape):
    """
    Attention Gate Module
    
    Helps the model focus on important regions and filter out irrelevant noise
    
    Args:
        g: Gating signal from decoder (higher resolution)
        s: Skip connection from encoder (lower resolution)
        inter_shape: Number of intermediate filters
    
    Returns:
        Attention-weighted skip connection
    """
    # Channel attention
    theta_x = layers.Conv2D(
        inter_shape, (1, 1), strides=(1, 1), padding='same'
    )(s)
    phi_g = layers.Conv2D(
        inter_shape, (1, 1), strides=(1, 1), padding='same'
    )(g)
    
    # Combine and activate
    f = layers.Activation('relu')(layers.add([theta_x, phi_g]))
    
    # Generate attention coefficients
    psi = layers.Conv2D(1, (1, 1), padding='same')(f)
    psi = layers.Activation('sigmoid')(psi)
    
    # Apply attention to skip connection
    return layers.multiply([s, psi])


def conv_block(x, num_filters, block_name=""):
    """
    Double Convolutional Block with Batch Normalization, Dropout, and L2 Regularization
    Includes regularization to prevent overfitting
    
    Args:
        x: Input tensor
        num_filters: Number of filters
        block_name: Name prefix for layers
    
    Returns:
        Output tensor
    """
    # L2 regularizer to penalize large weights
    reg = regularizers.l2(L2_REGULARIZATION)
    
    x = layers.Conv2D(
        num_filters, 
        kernel_size=3, 
        padding="same",
        kernel_regularizer=reg,
        name=f"{block_name}_conv1" if block_name else None
    )(x)
    x = layers.BatchNormalization(
        name=f"{block_name}_bn1" if block_name else None
    )(x)
    x = layers.Activation("relu")(x)
    x = layers.Dropout(MODEL_DROPOUT_RATE)(x)  # Dropout
    
    x = layers.Conv2D(
        num_filters, 
        kernel_size=3, 
        padding="same",
        kernel_regularizer=reg,
        name=f"{block_name}_conv2" if block_name else None
    )(x)
    x = layers.BatchNormalization(
        name=f"{block_name}_bn2" if block_name else None
    )(x)
    x = layers.Activation("relu")(x)
    x = layers.Dropout(MODEL_DROPOUT_RATE)(x)  # Dropout
    
    return x


def encoder_block(x, num_filters, block_name=""):
    """
    Encoder Block: Convolution + Max Pooling
    
    Args:
        x: Input tensor
        num_filters: Number of filters
        block_name: Name prefix for layers
    
    Returns:
        Tuple of (skip_connection, pooled_output)
    """
    skip = conv_block(x, num_filters, block_name)
    pool = layers.MaxPool2D((2, 2))(skip)
    return skip, pool


def decoder_block(x, skip, num_filters, block_name=""):
    """
    Decoder Block: Upsampling + Attention Gate + Concatenation + Convolution
    
    Args:
        x: Input tensor from previous decoder block
        skip: Skip connection from corresponding encoder block
        num_filters: Number of filters
        block_name: Name prefix for layers
    
    Returns:
        Output tensor
    """
    # Upsample
    x = layers.UpSampling2D((2, 2))(x)
    
    # Apply attention gate
    skip = attention_gate(x, skip, num_filters)
    
    # Concatenate upsampled and skip connection
    x = layers.Concatenate()([x, skip])
    
    # Convolution
    x = conv_block(x, num_filters, block_name)
    
    return x


def build_attention_unet(input_shape):
    """
    Build Attention U-Net Model for Medical Image Segmentation
    
    Architecture:
    - Encoder: 4 levels with 64, 128, 256, 512 filters
    - Bottleneck: 1024 filters
    - Decoder: 4 levels with attention gates
    - Output: Single channel sigmoid activation (binary segmentation)
    
    Args:
        input_shape: Tuple of (height, width, channels)
    
    Returns:
        Compiled Keras model
    """
    # Input layer
    inputs = layers.Input(shape=input_shape, name="input")
    
    # ========== ENCODER (Downsampling) ==========
    s1, p1 = encoder_block(inputs, ENCODER_FILTERS[0], "encoder_1")
    s2, p2 = encoder_block(p1, ENCODER_FILTERS[1], "encoder_2")
    s3, p3 = encoder_block(p2, ENCODER_FILTERS[2], "encoder_3")
    s4, p4 = encoder_block(p3, ENCODER_FILTERS[3], "encoder_4")
    
    # ========== BOTTLENECK ==========
    b1 = conv_block(p4, BOTTLENECK_FILTERS, "bottleneck")
    
    # ========== DECODER (Upsampling with Attention) ==========
    d1 = decoder_block(b1, s4, DECODER_FILTERS[0], "decoder_1")
    d2 = decoder_block(d1, s3, DECODER_FILTERS[1], "decoder_2")
    d3 = decoder_block(d2, s2, DECODER_FILTERS[2], "decoder_3")
    d4 = decoder_block(d3, s1, DECODER_FILTERS[3], "decoder_4")
    
    # ========== OUTPUT LAYER ==========
    # Sigmoid for binary segmentation (nerve vs background)
    outputs = layers.Conv2D(
        1, 
        kernel_size=1, 
        padding="same", 
        activation="sigmoid",
        name="output"
    )(d4)
    
    # Build model
    model = models.Model(
        inputs=inputs, 
        outputs=outputs, 
        name="AttentionUNet"
    )
    
    return model


class AttentionUNet(models.Model):
    """
    Custom Attention U-Net Model Class for advanced training
    Useful for custom training loops and distributed training
    """
    
    def __init__(self, input_shape=(256, 256, 1), **kwargs):
        super(AttentionUNet, self).__init__(**kwargs)
        
        self.input_layer = layers.Input(shape=input_shape)
        self.attention_unet = build_attention_unet(input_shape)
    
    def call(self, inputs, training=None):
        return self.attention_unet(inputs, training=training)
    
    def get_config(self):
        return {"input_shape": self.input_layer.shape}


def get_model_summary(input_shape=(256, 256, 1)):
    """
    Get model summary and print it
    
    Args:
        input_shape: Model input shape
    
    Returns:
        Model instance
    """
    model = build_attention_unet(input_shape)
    print("\n" + "="*80)
    print("MODEL ARCHITECTURE: Attention U-Net for Nerve Segmentation")
    print("="*80)
    model.summary()
    print("="*80 + "\n")
    return model


if __name__ == "__main__":
    # Test model creation
    model = get_model_summary()
    
    # Count total parameters
    total_params = model.count_params()
    print(f"Total Parameters: {total_params:,}")
    print(f"Trainable Parameters: {sum([tf.keras.backend.count_params(w) for w in model.trainable_weights]):,}")
