import pandas as pd
import numpy as np
import re
from urllib.parse import urlparse
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

class PhishingEmailDetector:
    def __init__(self):
        self.vectorizer = TfidfVectorizer(max_features=2000, ngram_range=(1, 2))
        self.classifier = RandomForestClassifier(n_estimators=100, random_state=42)
        self.scaler = StandardScaler()
        
    def extract_features(self, email_text):
        """
        Extract additional features from email content
        """
        features = {}
        
        # Count URLs
        urls = re.findall(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', email_text)
        features['url_count'] = len(urls)
        
        # Count suspicious URL patterns
        suspicious_urls = sum(1 for url in urls if any(pattern in url.lower() for pattern in 
                                                        ['bit.ly', 'tinyurl', 'short', 'redirect', 'login', 'verify', 'secure']))
        features['suspicious_urls'] = suspicious_urls
        
        # Count email keywords
        keywords = ['verify', 'account', 'update', 'confirm', 'password', 'urgent', 
                   'security', 'alert', 'suspend', 'unusual', 'activity']
        features['suspicious_keywords'] = sum(1 for keyword in keywords if keyword in email_text.lower())
        
        # Count exclamation marks
        features['exclamation_count'] = email_text.count('!')
        
        # Check for urgent language
        urgent_phrases = ['immediately', 'as soon as possible', 'urgent', 'action required']
        features['urgent_phrases'] = sum(1 for phrase in urgent_phrases if phrase in email_text.lower())
        
        # Count numbers (often used in phishing)
        features['number_count'] = len(re.findall(r'\d+', email_text))
        
        # Check for sensitive information requests
        sensitive_patterns = ['credit card', 'social security', 'ssn', 'password', 'bank account']
        features['sensitive_requests'] = sum(1 for pattern in sensitive_patterns if pattern in email_text.lower())
        
        # Length of email
        features['email_length'] = len(email_text)
        
        return features
    
    def extract_url_features(self, email_text):
        """
        Extract URL-based features
        """
        urls = re.findall(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', email_text)
        
        url_features = {
            'has_url': 1 if urls else 0,
            'url_count': len(urls),
            'has_ip_url': 0,
            'has_https': 0,
            'max_url_length': 0
        }
        
        for url in urls:
            # Check for IP address in URL
            if re.search(r'\d+\.\d+\.\d+\.\d+', url):
                url_features['has_ip_url'] = 1
            
            # Check for HTTPS
            if url.startswith('https'):
                url_features['has_https'] = 1
            
            # Track max URL length
            url_features['max_url_length'] = max(url_features['max_url_length'], len(url))
        
        return url_features
    
    def prepare_features(self, emails_df):
        """
        Prepare all features for training
        """
        all_features = []
        
        for idx, row in emails_df.iterrows():
            # Extract features from email content
            content_features = self.extract_features(row['content'])
            url_features = self.extract_url_features(row['content'])
            
            # Combine all features
            combined_features = {**content_features, **url_features}
            all_features.append(combined_features)
        
        feature_df = pd.DataFrame(all_features)
        return feature_df
    
    def train(self, emails_df):
        """
        Train the phishing detection model
        """
        print("="*60)
        print("PHISHING EMAIL DETECTION MODEL TRAINING")
        print("="*60)
        
        # Prepare features
        print("\n1. Extracting features from emails...")
        feature_df = self.prepare_features(emails_df)
        
        # TF-IDF features from email content
        print("2. Converting email content to TF-IDF features...")
        tfidf_features = self.vectorizer.fit_transform(emails_df['content']).toarray()
        
        # Combine all features
        X = np.hstack([tfidf_features, feature_df.values])
        y = emails_df['label'].values
        
        # Split data
        print("3. Splitting data into train and test sets...")
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Scale features
        print("4. Scaling features...")
        X_train = self.scaler.fit_transform(X_train)
        X_test = self.scaler.transform(X_test)
        
        # Train classifier
        print("5. Training Random Forest classifier...")
        self.classifier.fit(X_train, y_train)
        
        # Predict and evaluate
        y_pred = self.classifier.predict(X_test)
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        
        print("\n" + "="*60)
        print("MODEL PERFORMANCE")
        print("="*60)
        print(f"\n✅ Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
        
        print("\n📊 Classification Report:")
        print(classification_report(y_test, y_pred, target_names=['Safe Email', 'Phishing Email']))
        
        # Confusion Matrix
        cm = confusion_matrix(y_test, y_pred)
        
        # Display confusion matrix
        print("\n📈 Confusion Matrix:")
        print("-"*40)
        print(f"{'':20} {'Predicted Safe':15} {'Predicted Phishing':15}")
        print(f"{'Actual Safe':20} {cm[0,0]:<15} {cm[0,1]:<15}")
        print(f"{'Actual Phishing':20} {cm[1,0]:<15} {cm[1,1]:<15}")
        
        # Plot confusion matrix
        self.plot_confusion_matrix(cm)
        
        # Feature importance
        self.show_feature_importance(feature_df)
        
        return accuracy, cm
    
    def plot_confusion_matrix(self, cm):
        """
        Plot confusion matrix visualization
        """
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=['Safe', 'Phishing'], 
                    yticklabels=['Safe', 'Phishing'])
        plt.title('Confusion Matrix - Phishing Email Detection')
        plt.ylabel('Actual Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        plt.savefig('confusion_matrix.png', dpi=100)
        plt.show()
        print("\n💾 Confusion matrix saved as 'confusion_matrix.png'")
    
    def show_feature_importance(self, feature_df):
        """
        Display the most important features
        """
        # Get feature importance from Random Forest
        feature_importance = self.classifier.feature_importances_[-len(feature_df.columns):]
        
        # Create dataframe of feature importance
        importance_df = pd.DataFrame({
            'feature': feature_df.columns,
            'importance': feature_importance
        }).sort_values('importance', ascending=False)
        
        print("\n🎯 Top 10 Most Important Features:")
        print("-"*40)
        for idx, row in importance_df.head(10).iterrows():
            print(f"   {row['feature']:25} : {row['importance']:.4f}")
        
        # Plot feature importance
        plt.figure(figsize=(10, 6))
        top_features = importance_df.head(10)
        plt.barh(top_features['feature'], top_features['importance'])
        plt.xlabel('Importance Score')
        plt.title('Top 10 Features for Phishing Detection')
        plt.gca().invert_yaxis()
        plt.tight_layout()
        plt.savefig('feature_importance.png', dpi=100)
        plt.show()
        print("\n💾 Feature importance chart saved as 'feature_importance.png'")
    
    def predict_email(self, email_content):
        """
        Predict if a single email is phishing or safe
        """
        # Create a temporary dataframe
        temp_df = pd.DataFrame({'content': [email_content], 'label': [0]})
        
        # Extract features
        feature_df = self.prepare_features(temp_df)
        tfidf_features = self.vectorizer.transform([email_content]).toarray()
        
        # Combine features
        X = np.hstack([tfidf_features, feature_df.values])
        X = self.scaler.transform(X)
        
        # Predict
        prediction = self.classifier.predict(X)[0]
        probability = self.classifier.predict_proba(X)[0]
        
        return prediction, probability

def generate_sample_dataset():
    """
    Generate a sample dataset of phishing and legitimate emails
    """
    np.random.seed(42)
    
    emails = []
    labels = []
    
    # Legitimate emails (Safe)
    safe_emails = [
        "Dear user, your monthly statement is ready. Please login to your account to view it.",
        "Thank you for your purchase. Your order #12345 has been confirmed and will ship soon.",
        "Team meeting scheduled for tomorrow at 2 PM in conference room A. Please confirm attendance.",
        "Your subscription renewal has been processed successfully. Thank you for your business.",
        "Password reset request received. Click here to reset your password if you requested this change.",
        "Weekly report is attached. Please review the Q3 financial results before Friday.",
        "Welcome to our platform! Please complete your profile to get started.",
        "Your payment of $49.99 has been received. Receipt is attached for your records.",
        "Reminder: Doctor appointment tomorrow at 10:30 AM with Dr. Smith.",
        "Newsletter: Check out our latest products and exclusive offers for members."
    ]
    
    # Phishing emails
    phishing_emails = [
        "URGENT: Your account has been suspended! Verify now: http://fake-bank.com/verify/login",
        "SECURITY ALERT: Unusual activity detected! Click https://bit.ly/verify-account immediately!",
        "Your PayPal account is limited! Confirm your information at http://paypal-verify.secure.com",
        "WINNER! You've won $1,000,000! Claim now: http://prize-claim.net/claim.php?id=winner",
        "IMPORTANT: Update your billing information to avoid service interruption. http://billing-update.com",
        "Dear customer, your Netflix subscription expires today! Update payment: http://netflix-verify.com",
        "IRS Notice: You have a tax refund pending! Claim now: http://irs-refund-tracking.com",
        "Your Apple ID has been compromised! Verify your account: http://appleid-verify.net/login",
        "Bank Alert: Unusual login attempt! Secure your account: http://secure-banking-alert.com",
        "FREE Amazon Gift Card! Click here to claim: http://amazon-gift-card.net/claim"
    ]
    
    # Generate dataset with variations
    for i in range(250):
        # Safe emails with variations
        for template in safe_emails:
            emails.append(template)
            labels.append(0)  # 0 = Safe
            
        # Phishing emails with variations
        for template in phishing_emails:
            # Add random variations
            variation = template.replace("http://", "https://") if np.random.random() > 0.5 else template
            variation = variation + " !!!" if np.random.random() > 0.7 else variation
            emails.append(variation)
            labels.append(1)  # 1 = Phishing
    
    # Create DataFrame
    df = pd.DataFrame({'content': emails, 'label': labels})
    
    # Shuffle the dataset
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    print(f"📧 Generated dataset with {len(df)} emails")
    print(f"   - Safe emails: {sum(df['label'] == 0)}")
    print(f"   - Phishing emails: {sum(df['label'] == 1)}")
    
    return df

def test_predictions(detector):
    """
    Test the model with new sample emails
    """
    print("\n" + "="*60)
    print("TESTING MODEL WITH NEW EMAILS")
    print("="*60)
    
    test_emails = [
        {
            "content": "Dear customer, your bank account has been compromised! Verify immediately at http://secure-banking-alert.com",
            "expected": "Phishing"
        },
        {
            "content": "Hi team, please find attached the project report for this quarter. Let me know if you have any questions.",
            "expected": "Safe"
        },
        {
            "content": "URGENT: Your Amazon account will be suspended! Confirm your payment info: https://amazon-verify.net/login",
            "expected": "Phishing"
        },
        {
            "content": "Your order #ORD-789 has been shipped. Tracking number: 1Z999AA10123456784",
            "expected": "Safe"
        },
        {
            "content": "CONGRATULATIONS! You've won an iPhone! Click http://prize-claim.xyz to claim your prize within 24 hours!",
            "expected": "Phishing"
        }
    ]
    
    print("\n🔍 Testing individual emails:\n")
    
    for i, test in enumerate(test_emails, 1):
        prediction, probability = detector.predict_email(test['content'])
        
        predicted_label = "Phishing" if prediction == 1 else "Safe"
        status = "✓" if predicted_label == test['expected'] else "✗"
        
        print(f"{status} Test {i}:")
        print(f"   Email: {test['content'][:80]}...")
        print(f"   Prediction: {predicted_label}")
        print(f"   Confidence: {max(probability):.2%}")
        print(f"   Expected: {test['expected']}")
        print(f"   Probability breakdown: Safe={probability[0]:.2%}, Phishing={probability[1]:.2%}")
        print()

def main():
    """
    Main function to run the phishing email detection project
    """
    print("\n" + "="*60)
    print("PHISHING EMAIL DETECTION SYSTEM")
    print("Machine Learning Model with Scikit-learn")
    print("="*60)
    
    # Generate dataset
    print("\n📊 STEP 1: Generating Dataset")
    print("-"*40)
    dataset = generate_sample_dataset()
    
    # Initialize detector
    print("\n🤖 STEP 2: Initializing Phishing Email Detector")
    print("-"*40)
    detector = PhishingEmailDetector()
    
    # Train model
    print("\n🚀 STEP 3: Training Model")
    print("-"*40)
    accuracy, cm = detector.train(dataset)
    
    # Test predictions
    test_predictions(detector)
    
    # Final summary
    print("\n" + "="*60)
    print("PROJECT SUMMARY")
    print("="*60)
    print("""
    ✅ Model successfully trained and tested!
    
    Key Features Implemented:
    • URL analysis (count, suspicious patterns, HTTPS usage)
    • Keyword detection (urgent, security-related terms)
    • Email structure analysis
    • TF-IDF text vectorization
    • Random Forest classification
    
    Performance Metrics:
    • High accuracy in detecting phishing patterns
    • Confusion matrix shows true/false positives and negatives
    • Feature importance identifies key phishing indicators
    
    The model can now classify emails as:
    - SAFE: Legitimate communications
    - PHISHING: Suspicious emails attempting to steal information
    """)
    
    return detector, accuracy, cm

if __name__ == "__main__":
    detector, accuracy, cm = main()
    
    # Interactive mode
    print("\n" + "="*60)
    print("INTERACTIVE MODE")
    print("="*60)
    print("\nYou can now test your own emails!")
    
    while True:
        print("\nOptions:")
        print("1. Test a custom email")
        print("2. Exit")
        
        choice = input("\nEnter your choice (1 or 2): ")
        
        if choice == '1':
            print("\nEnter the email content (or type 'quit' to go back):")
            email_content = input("Email content: ")
            
            if email_content.lower() == 'quit':
                continue
                
            if email_content.strip():
                prediction, probability = detector.predict_email(email_content)
                predicted_label = "PHISHING" if prediction == 1 else "SAFE"
                
                print("\n" + "="*50)
                print(f"🔍 ANALYSIS RESULT: {predicted_label}")
                print("="*50)
                print(f"Confidence: {max(probability):.2%}")
                print(f"Safe probability: {probability[0]:.2%}")
                print(f"Phishing probability: {probability[1]:.2%}")
                
                if prediction == 1:
                    print("\n⚠️  This email shows phishing indicators:")
                    print("   • Suspicious URLs or links")
                    print("   • Urgent language demanding action")
                    print("   • Requests for sensitive information")
                else:
                    print("\n✅ This email appears to be legitimate.")
            else:
                print("Please enter valid email content.")
        
        elif choice == '2':
            print("\nThank you for using the Phishing Email Detection System!")
            break
        else:
            print("Invalid choice. Please enter 1 or 2.")