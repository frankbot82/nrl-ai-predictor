import torch
import torch.nn as nn
import torch.optim as optim
import os

class NRLTrainer:
    def __init__(self, model, learning_rate=0.001):
        self.model = model
        self.cls_criterion = nn.CrossEntropyLoss()
        self.reg_criterion = nn.MSELoss()
        self.optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)

    def train(self, X_train, y_train, epochs=100):
        """Trains the model for the given number of epochs with hybrid loss."""
        self.model.train()
        y_class, y_reg = y_train
        print(f"Starting multi-task training for {epochs} epochs...")
        
        X_train_t = torch.FloatTensor(X_train)
        y_class_t = torch.LongTensor(y_class)
        y_reg_t = torch.FloatTensor(y_reg).view(-1, 1)

        for epoch in range(epochs):
            self.optimizer.zero_grad()
            cls_out, reg_out = self.model(X_train_t)
            
            loss_cls = self.cls_criterion(cls_out, y_class_t)
            loss_reg = self.reg_criterion(reg_out, y_reg_t)
            
            # Scale regression loss so it doesn't overpower classification
            loss = loss_cls + 0.001 * loss_reg 
            
            loss.backward()
            self.optimizer.step()

            if (epoch + 1) % 20 == 0:
                print(f'Epoch [{epoch+1}/{epochs}], Cls Loss: {loss_cls.item():.4f}, Reg Loss: {loss_reg.item():.4f}')

    def evaluate(self, X_test, y_test):
        """Evaluates model performance on both tasks."""
        self.model.eval()
        y_c_test, y_r_test = y_test
        X_test_t = torch.FloatTensor(X_test)
        y_c_test_t = torch.LongTensor(y_c_test)
        y_r_test_t = torch.FloatTensor(y_r_test).view(-1, 1)

        with torch.no_grad():
            cls_out, reg_out = self.model(X_test_t)
            
            # Classification Accuracy
            _, predicted = torch.max(cls_out.data, 1)
            total = y_c_test_t.size(0)
            correct = (predicted == y_c_test_t).sum().item()
            accuracy = 100 * correct / total
            
            # Regression Error (MAE)
            mae = torch.abs(reg_out - y_r_test_t).mean().item()
            
            print(f'Validation Accuracy: {accuracy:.2f}% | Total Points MAE: {mae:.2f}')
            return accuracy, mae

    def save_model(self, path="model.pth"):
        """Saves model weights to disk."""
        torch.save(self.model.state_dict(), path)
        print(f"Model saved to {path}")

    def load_model(self, path="model.pth"):
        """Loads model weights from disk."""
        if os.path.exists(path):
            self.model.load_state_dict(torch.load(path, weights_only=True))
            print(f"Model loaded from {path}")
            return True
        return False
