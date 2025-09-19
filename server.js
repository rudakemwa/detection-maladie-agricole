const express = require('express');
const bodyParser = require('body-parser');
const multer = require('multer');
const tf = require('@tensorflow/tfjs');
const fs = require('fs');
const path = require('path');
const jpeg = require('jpeg-js');
const pngjs = require('pngjs');
const admin = require('firebase-admin');

const app = express();
const port = 3000;

// Middleware
app.use(bodyParser.json());

// Configuration de multer
const storage = multer.memoryStorage();
const upload = multer({ storage: storage });

// Initialisation de Firebase
const serviceAccount = require('./serviceAccountKey.json');
admin.initializeApp({
  credential: admin.credential.cert(serviceAccount)
});
const db = admin.firestore();

// Déclaration des variables pour le modèle et les labels
let model;
let labels;

// Fonction pour charger le modèle et les labels
async function loadModel() {
  try {
    const modelPath = path.join(__dirname, 'model', 'model.json');
    if (!fs.existsSync(modelPath)) {
      console.error(`Erreur: Le fichier du modèle n'existe pas à l'emplacement: ${modelPath}`);
      return;
    }
    const modelJson = JSON.parse(fs.readFileSync(modelPath, 'utf-8'));
    model = await tf.loadLayersModel(tf.io.fromMemory(modelJson));
    console.log('Modèle TensorFlow chargé avec succès.');

    const labelsPath = path.join(__dirname, 'model', 'labels.txt');
    if (!fs.existsSync(labelsPath)) {
      console.error(`Erreur: Le fichier des labels n'existe pas à l'emplacement: ${labelsPath}`);
      return;
    }
    const labelsData = fs.readFileSync(labelsPath, 'utf-8');
    labels = labelsData.split('\n')
                      .map(label => label.trim())
                      .filter(label => label !== '');
    console.log('Labels chargés avec succès.');

  } catch (error) {
    console.error('Erreur lors du chargement du modèle ou des labels:', error);
  }
}

// Route d'accueil
app.get('/', (req, res) => {
  res.send('Bienvenue sur l\'API de détection de maladies agricoles!');
});

// Route pour l'inscription d'un nouvel utilisateur
app.post('/api/auth/register', async (req, res) => {
    const { email, password } = req.body;

    if (!email || !password) {
        return res.status(400).json({ error: 'Email et mot de passe sont requis.' });
    }

    try {
        const userRecord = await admin.auth().createUser({
            email: email,
            password: password,
        });

        res.status(201).json({
            message: 'Utilisateur créé avec succès.',
            uid: userRecord.uid,
            email: userRecord.email
        });
    } catch (error) {
        console.error('Erreur lors de la création de l\'utilisateur:', error);
        res.status(400).json({ error: error.message });
    }
});

// Route pour la connexion d'un utilisateur existant
app.post('/api/auth/login', async (req, res) => {
    const { email, password } = req.body;

    if (!email || !password) {
        return res.status(400).json({ error: 'Email et mot de passe sont requis.' });
    }

    try {
        const userRecord = await admin.auth().getUserByEmail(email);

        res.status(200).json({
            message: 'Utilisateur trouvé avec succès.',
            uid: userRecord.uid,
            email: userRecord.email
        });
    } catch (error) {
        console.error('Erreur lors de la connexion de l\'utilisateur:', error);
        res.status(400).json({ error: error.message });
    }
});

// Route pour la détection de maladies
app.post('/api/detect-disease', upload.single('image'), async (req, res) => {
    if (!req.file) {
      return res.status(400).send('Aucune image n\'a été téléchargée.');
    }
    if (!model || !labels) {
      return res.status(503).send('Le modèle IA n\'est pas encore chargé. Veuillez réessayer plus tard.');
    }

    try {
      const imageBuffer = req.file.buffer;
      let decoded;

      if (req.file.mimetype === 'image/jpeg') {
        decoded = jpeg.decode(imageBuffer, true);
      } else if (req.file.mimetype === 'image/png') {
        const png = new pngjs.PNG({ filterType: 4 });
        decoded = await new Promise((resolve, reject) => {
          png.parse(imageBuffer, (err, data) => {
            if (err) reject(err);
            resolve({
              data: data.data,
              width: data.width,
              height: data.height
            });
          });
        });
      } else {
        return res.status(400).send('Format d\'image non pris en charge. Veuillez utiliser un JPEG ou un PNG.');
      }

      const numChannels = decoded.data.length / (decoded.width * decoded.height);
      let tensor = tf.tensor3d(decoded.data, [decoded.height, decoded.width, numChannels]);
      if (numChannels === 4) {
        tensor = tensor.slice([0, 0, 0], [decoded.height, decoded.width, 3]);
      }

      const resized = tf.image.resizeBilinear(tensor, [224, 224]);
      const normalized = resized.div(tf.scalar(255.0));
      const batched = normalized.expandDims(0);

      const predictions = await model.predict(batched);
      const scores = await predictions.array();

      const maxIndex = scores[0].indexOf(Math.max(...scores[0]));
      const confidence = scores[0][maxIndex];

      // Vérification clé : si le label est vide ou indéfini, on le remplace par "unknown"
      const detectedLabel = labels[maxIndex] || 'unknown';

      // Assurez-vous d'avoir un document nommé 'unknown' dans votre collection 'diseases' dans Firestore
      const docRef = db.collection('diseases').doc(detectedLabel);
      const doc = await docRef.get();
      let treatmentInfo = {
        description: "Informations non disponibles pour cette maladie.",
        treatment: "Veuillez consulter un expert agricole."
      };

      if (doc.exists) {
        treatmentInfo = doc.data();
      }

      const userId = req.body.userId || 'guest';

      const detectionData = {
          userId: userId,
          disease: detectedLabel,
          confidence: confidence,
          treatment: treatmentInfo.treatment,
          timestamp: new Date()
      };

      await db.collection('detections').add(detectionData);
      console.log('Détection enregistrée avec succès dans la base de données.');

      res.json({
        success: true,
        result: detectedLabel,
        confidence: confidence,
        treatment: treatmentInfo.treatment,
        description: treatmentInfo.description
      });

    } catch (error) {
      console.error('Erreur lors de la détection:', error);
      res.status(500).send('Erreur interne du serveur.');
    }
});

// Démarrage du serveur et chargement du modèle
app.listen(port, () => {
  console.log(`Le serveur est en cours d'exécution sur http://localhost:${port}`);
  loadModel();
});