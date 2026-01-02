import tensorflow as tf
import os

# Load the trained model
graph = tf.compat.v1.GraphDef()
with tf.io.gfile.GFile('retrained_graph.pb', 'rb') as f:
    graph.ParseFromString(f.read())

with tf.compat.v1.Session() as sess:
    tf.import_graph_def(graph, name='')
    softmax_tensor = sess.graph.get_tensor_by_name('final_result:0')

    # Load labels
    with open('retrained_labels.txt') as f:
        labels = f.read().splitlines()

    # Folder containing all test images
    test_folder = r'Testing Data Set'

    # Loop through all images in the folder
    for filename in os.listdir(test_folder):
        if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
            image_path = os.path.join(test_folder, filename)
            
            # Read image as raw bytes
            with tf.io.gfile.GFile(image_path, 'rb') as f:
                image_data = f.read()

            # Run prediction
            predictions = sess.run(softmax_tensor, {'DecodeJpeg/contents:0': image_data})
            top_prediction = predictions[0].argmax()
            
            print(f"Image: {filename} --> Predicted Class Index: {top_prediction}, Predicted Label: {labels[top_prediction]}")
