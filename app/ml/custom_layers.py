import tensorflow as tf


@tf.keras.utils.register_keras_serializable(package="Custom", name="GCNLayer")
class GCNLayer(tf.keras.layers.Layer):
    def __init__(self, output_dim, activation=None, **kwargs):
        super(GCNLayer, self).__init__(**kwargs)
        self.output_dim = output_dim
        self.activation = tf.keras.activations.get(activation)

    def build(self, input_shape):
        self.w = self.add_weight(
            shape=(input_shape[0][-1], self.output_dim),
            initializer="glorot_uniform",
            trainable=True,
            name="gcn_weight",
        )

    def call(self, inputs):
        H, A_norm = inputs
        hw = tf.matmul(H, self.w)
        output = tf.einsum("bij,bjk->bik", A_norm, hw)
        if self.activation is not None:
            output = self.activation(output)
        return output

    def compute_output_shape(self, input_shape):
        H_shape = input_shape[0]
        return (H_shape[0], H_shape[1], self.output_dim)

    def get_config(self):
        config = super(GCNLayer, self).get_config()
        config.update(
            {
                "output_dim": self.output_dim,
                "activation": tf.keras.activations.serialize(self.activation),
            }
        )
        return config