"""
Created on Wed Sep 24 10:58:05 2025
@author: Ambar Perez Garcia

Functions needed to execute the main code.
"""

import ee
import geemap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Visualization palettes
rgbS2 = {'bands': ['B4', 'B3', 'B2'], 'min': 0.0, 'max': 3000}
legend_colors = ['ACD7E9', 'BBCF9E', 'FFFFFF']

# Functions to open polygons from GEE
def load_main_area(user, location):
    """ Function to load the polygon of the area of study stored in GEE.
        Input:
            - user: identifies the user to use the correct path to load the polygons.
            - location: identifies the river.
        Output:
            - area: polygon with the main area of study.
    """
    if user == "Ambar":
        area = ee.FeatureCollection('projects/ee-ambarjade1/assets/' + location + '/MainArea').geometry()
    # elif user == "?": # Include your name and project details

    return area

def load_polygons(user, location, start, end): 
    """ Function to load the polygons stored in GEE.
        Input:
            - user: identifies the user to use the correct path to load the polygons.
            - location: identifies the river.
            - start: value of the first image to start loading (usually 1).
            - end: value of the last image to load (depending if you are loading all images or only a set).
        Output:
            - classes: a list with all the features of the images.
    """

    # Load the features of all images
    classes_dict = {}
    for i in range(start, end):
    
        if user == "Ambar":
            class_water = ee.FeatureCollection(f'projects/ee-ambarjade1/assets/' + location + f'/Water/C{i}_Water').geometry()
            class_plastic = ee.FeatureCollection(f'projects/ee-ambarjade1/assets/' + location + f'/Plastics/C{i}_Plastic').geometry()
            if location != "Ghana" and not (location == "General" and i in [3, 4, 8]): # Data with no vegetation
                class_veget = ee.FeatureCollection(f'projects/ee-ambarjade1/assets/' + location + f'/Vegetation/C{i}_Vegetation').geometry()            
        
        # Include your project details
        #elif user == "?":
            
        if location == "Ghana": classes_dict[f'classes_Img{i}'] = ee.FeatureCollection([
            ee.Feature(class_plastic, {'class': 2}),
            ee.Feature(class_water, {'class': 0})]);

        else: classes_dict[f'classes_Img{i}'] = ee.FeatureCollection([
            ee.Feature(class_plastic, {'class': 2}),
            ee.Feature(class_veget, {'class': 1}),
            ee.Feature(class_water, {'class': 0})]);
    
    # Create a class for each image and combine them
    classes = [classes_dict[f'classes_Img{i}'] for i in range(start, end)]

    return classes


def index_addition(image, index_list):
    """
    Include spectral indices in the data.
    """
    PI = image.expression('(NIR / (NIR + RED))', {'NIR': image.select('B8').multiply(0.0001), 'RED': image.select('B4').multiply(0.0001), }).rename('PI')

    NDVI = image.normalizedDifference(['B8', 'B4']).rename('NDVI')

    MNDBI = image.normalizedDifference(['B11', 'B8']).rename('MNDBI')
    
    SI13 = image.normalizedDifference(['B3', 'B1']).rename('SI13')

    FDI = image.expression(
        '(NIR - (RE2 + ((SWIR1 - RE2) * ((833 - 665) / (1610 - 665)) * 10)))', {
            'SWIR1': image.select('B11').multiply(0.0001),
            'NIR': image.select('B8').multiply(0.0001),
            'RE2': image.select('B6').multiply(0.0001),
        }).rename('FDI')

    index_dict = {
        'PI': PI,
        'NDVI': NDVI,
        'MNDBI': MNDBI,
        'FDI': FDI,
        'SI13': SI13
    }

    bands_to_add = [index_dict[i] for i in index_list if i in index_dict]
    new_bands = ee.Image.cat(bands_to_add)

    return image.addBands(new_bands)


def mean_spectra(data, bands, class_names, title, factor = 10000, colors = {0: '#8da0cb', 1: '#66c2a5', 2: '#fc8d62'}):
    # factor: S2 Harmonized is multiplied by 10.000
    # Colours for colour-blind
    
    # Reduce with grouping by 'class'
    classMeans = data.reduceColumns(
        reducer=ee.Reducer.mean().combine(ee.Reducer.stdDev(), '', True).repeat(len(bands)).group(
            groupField=0,
            groupName='class'
        ),
        selectors=['class'] + bands
    ).get('groups')
    
    # Convert to client-side list
    group_list = ee.List(classMeans).getInfo()
    
    # Format to DataFrame
    df = pd.DataFrame([{
        'class': g['class'],
        **{f'{b}_mean': m for b, m in zip(bands, g['mean'])},
        **{f'{b}_stdDev': s for b, s in zip(bands, g['stdDev'])}
        }
        for g in group_list
    ])
        
    # Plot
    for c in df['class'].unique():
        subset = df[df['class'] == c] 
        mean = subset[[f'{b}_mean' for b in bands]].values[0] / factor
        std = subset[[f'{b}_stdDev' for b in bands]].values[0] / factor
        plt.plot(bands, mean, label=class_names.get(c, f'Class {c}'), color=colors[c])
        plt.fill_between(bands, mean - std, mean + std, alpha=0.2, color=colors[c])
    plt.xlabel('Band', fontsize=17)
    plt.ylabel('Mean Reflectance', fontsize=17)
    plt.title(title + ': Spectral Signature per Class', fontsize=16)
    #plt.legend(fontsize=14, loc='upper left', bbox_to_anchor=(1.02, 1), borderaxespad=0)
    #plt.tight_layout(rect=[0, 0, 0.85, 1])
    plt.tick_params(axis='both', labelsize=16)
    plt.xticks(rotation=45)
    plt.grid(True)
    plt.savefig(f"MeanSpectra_{title}_{len(bands)}.png", dpi=300)
    plt.show()

def boxplot_spectra(data, bands, class_names, title, factor = 10000, colors={'Water':'#8da0cb', 'Vegetation':'#66c2a5', 'Plastic':'#fc8d62'}):
    # Colours for colour-blind

    # Sample limited data
    selectors = ['class'] + bands
    sample = data.select(selectors)
    info = sample.getInfo()

    # Normalize properties to flat DataFrame
    features = info['features']
    props = [f['properties'] for f in features]
    df = pd.DataFrame(props)
    df['class'] = df['class'].astype(int)

    # Reshape to long format
    df_long = df.melt(id_vars='class', value_vars=bands, var_name='Band', value_name='Reflectance')
    df_long['Reflectance'] = df_long['Reflectance'] / factor
    df_long['Class Name'] = df_long['class'].map(class_names)

    # Plot boxplot
    sns.boxplot(data=df_long, x='Band', y='Reflectance', hue='Class Name', palette=colors, fliersize=1, linewidth=1.7, fill=False, gap=.1, medianprops={"color": "k", "linewidth": 1.5})
    plt.title(f"{title}: Boxplot of Spectral Reflectance", fontsize=18)
    plt.xlabel('Band', fontsize=17)
    plt.ylabel('Reflectance', fontsize=17)
    #plt.legend(title='Class', fontsize=16)
    plt.tick_params(axis='both', labelsize=16)
    plt.grid(True)
    plt.savefig(f"BoxplotSpectra_{title}_{len(bands)}.png", dpi=300)
    plt.show()


############################################################
####################### ML PIPELINE #######################
############################################################

def ml_train_pipeline(n_train_images, train_images, classes_train, area, bands, scale, train_dataset_percent, model, repeat = 1):
    models = []
    regions = []
    
    # Mix all the samples from the 10 images to train the model
    for i in range(n_train_images):
        # Access an image by index (e.g., the second image)
        full_image = train_images[i]       # All bands
        image = full_image.select(bands)   # Selected bands
        image_name = str(image.getInfo()['id'])
    
        # Merge samples
        if i == 0:
            # Get the values for all pixels in each ROI in the training.
            sample = image.sampleRegions(collection=classes_train[i], properties=['class'], scale=scale)
    
        else:
            sample_i = image.sampleRegions(collection=classes_train[i], properties=['class'], scale=scale)
            sample = sample.merge(sample_i)
        regions.append(sample)
    
    # Repeat the train 10 times and obtain the mean accuracy
    print("\nModel: " + model)
    acc = np.zeros((repeat))
    
    # Training loop
    for i in range(repeat):    
        # Split data in train and test dataset randomly
        sample_i = sample.randomColumn('random', i) # Add random column to split
        train = sample_i.filter('random <= ' + train_dataset_percent)
        test = sample_i.filter('random > ' + train_dataset_percent)
    
        # Create a Random Forest classifier with custom parameters.
        #******************************************************/
        if model == 'RF': classifier = ee.Classifier.smileRandomForest(numberOfTrees=200) # maxNodes
        #******************************************************/
    
        # Train the classifier and classify
        train_classifier = classifier.train(train, 'class', bands)
        classified_img = image.clip(area).classify(train_classifier)
        models.append(train_classifier)
        
        # Classify the validation data.
        validated = test.classify(train_classifier)
        
        # Get a confusion matrix representing expected accuracy.
        test_cfm = validated.errorMatrix('class', 'classification') # True label, Predicted label
        acc[i] = test_cfm.accuracy().getInfo()
        print('Validation overall accuracy:', acc[i])
        print('Validation F1-score:', test_cfm.fscore().getInfo())
        print('Validation confusion matrix:', test_cfm.getInfo())
    
    # Final results
    print('\nMean accuracy of', repeat, 'runs:', np.mean(acc))

    return acc, models, regions

def ml_val_pipeline(n_test_images, test_images, train_classifier, classes_test, area, bands, scale, model, Map):
    acc_test = np.zeros((n_test_images))
    f1_plastics = np.zeros((n_test_images))
    num_classes = classes_test[0].size().getInfo() - 1

    for i in range(n_test_images):
        # Access an image by index 
        full_image = test_images[i]        # All bands
        image = full_image.select(bands)   # Selected bands
        image_name = str(image.getInfo()['id'])
        print("\nSentinel 2 images id: ", image_name);
        
        # Map
        Map.addLayer(image, rgbS2, image_name);
        
        # Test with the new image
        classified_img = image.clip(area).classify(train_classifier)
        # Display the classification result and the input image.
        Map.addLayer(classified_img, {'min': 0, 'max': num_classes, 'palette': legend_colors}, model + ' ' + image_name);
    
        # Get the values for all pixels in each ROI in the training.
        sample_test = image.sampleRegions(collection=classes_test[i], properties=['class'], scale=scale)
        
        # Classify the validation data.
        validated = sample_test.classify(train_classifier)
        
        # Get a confusion matrix representing expected accuracy.
        test_cfm = validated.errorMatrix('class', 'classification') # True label, Predicted label
        acc_test[i] = test_cfm.accuracy().getInfo()
        f1_plastics[i] = test_cfm.fscore().getInfo()[2]
        print('Validation overall accuracy:', acc_test[i])
        print('Validation F1-score:', test_cfm.fscore().getInfo())
        print('Validation confusion matrix:', test_cfm.getInfo())
    
    # Final results
    print('\nMean accuracy of test images:', np.mean(acc_test))
    print('Mean F1-score of plastics:', np.mean(f1_plastics))
    return acc_test, f1_plastics
