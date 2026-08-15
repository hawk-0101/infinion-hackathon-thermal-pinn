import torch
import torch.nn as nn
import numpy as np
import os



class ThermalPINN(nn.Module):
    """
    Physics-Informed Neural Network for Infineon chip thermal modeling.
    Simplified for hackathon: data-driven + soft physics constraints
    """
    def __init__(self, hidden_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(4, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )
        
        # Physics constants (Infineon AURIX/OPTIREG typical values)
        self.alpha = 0.9          # Thermal diffusivity mm²/s
        self.r_ds_on = 0.05       # On-resistance (Ohms)
        self.r_th = 45.0          # Thermal resistance °C/W
        self.ambient = 25.0       # Ambient temp °C
        
    def forward(self, x):
        """
        x: [batch, 4] -> [duty_cycle, frequency_khz, current_a, time_sec]
        returns: junction_temperature
        """
        return self.net(x) + self.ambient  # Add ambient baseline
    
    def physics_loss(self, x, T_pred):
        """Enforce heat equation constraints - FIXED VERSION"""
        # CRITICAL FIX: Enable gradients on input
        x = x.clone().requires_grad_(True)
        
        # Recompute forward to get gradients w.r.t x
        T_pred = self.forward(x)
        
        # Gradients for physics
        grads = torch.autograd.grad(T_pred, x, grad_outputs=torch.ones_like(T_pred),
                                   create_graph=True)[0]
        dT_dt = grads[:, 3:4]  # Time derivative
        
        # Heat generation from switching losses
        duty = x[:, 0:1]
        curr = x[:, 2:3]
        
        # Power dissipation: P = I² * R * duty_cycle
        Q = (curr ** 2) * self.r_ds_on * duty
        
        # Steady state temp
        T_steady = self.ambient + Q * self.r_th
        
        # Physics: at steady state (t->inf), T should approach T_steady
        # But we also care about transient: dT/dt should be proportional to (T_steady - T)
        transient_residual = dT_dt - (T_steady - T_pred) * 0.5  # Simplified dynamics
        
        return torch.mean(transient_residual ** 2)
    
    def train_pinn(self, epochs=5000, save_path=None):
        """Quick training on synthetic Infineon data"""
        optimizer = torch.optim.Adam(self.parameters(), lr=1e-3)
        
        # Generate synthetic training data
        n_samples = 1000
        X_train = torch.rand(n_samples, 4)
        X_train[:, 0] *= 0.95  # Duty 0-0.95
        X_train[:, 1] *= 190   # Freq 0-190 kHz
        X_train[:, 1] += 10    # Freq 10-200 kHz  
        X_train[:, 2] *= 4.9   # Current 0-4.9A
        X_train[:, 2] += 0.1   # Current 0.1-5A
        X_train[:, 3] *= 10    # Time 0-10s
        
        # Target: empirical thermal model T = Ta + P*Rth*(1 - exp(-t/tau))
        P = (X_train[:, 2] ** 2) * self.r_ds_on * X_train[:, 0]
        T_steady = self.ambient + P * self.r_th
        tau = 3.0  # Thermal time constant
        T_target = T_steady * (1 - torch.exp(-X_train[:, 3]/tau))
        
        print(f"Training PINN for {epochs} epochs...")
        for epoch in range(epochs):
            optimizer.zero_grad()
            
            T_pred = self.forward(X_train).squeeze()
            data_loss = torch.mean((T_pred - T_target) ** 2)
            
            # Only compute physics loss after some initial training
            if epoch > 1000 and epoch % 10 == 0:
                phys_loss = self.physics_loss(X_train, T_pred)
            else:
                phys_loss = torch.tensor(0.0)
            
            total_loss = data_loss + 0.01 * phys_loss
            
            total_loss.backward()
            optimizer.step()
            
            if epoch % 1000 == 0:
                print(f"Epoch {epoch}, Data Loss: {data_loss.item():.4f}")
        
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            torch.save(self.state_dict(), save_path)
            print(f"✓ Saved PINN to {save_path}")
        
        return self

def load_or_train_pinn(model_path="D:/hackathon_infineon/models/thermal_pinn.pt"):
    """Load existing or train new"""
    model = ThermalPINN()
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, weights_only=True))
        print("✓ Loaded trained PINN")
    else:
        print("✗ No existing model found. Training new PINN...")
        model.train_pinn(save_path=model_path)
    model.eval()
    return model

if __name__ == "__main__":
    # Train now
    model = load_or_train_pinn()
    
    # Test inference
    test_cases = [
        [0.5, 100, 2.0, 5.0],   # Safe case
        [0.95, 200, 5.0, 8.0],  # Danger case
    ]
    
    print("\nTesting predictions:")
    with torch.no_grad():
        for case in test_cases:
            x = torch.tensor([case], dtype=torch.float32)
            temp = model(x).item()
            status = "DANGER" if temp > 150 else "SAFE"
            print(f"  Duty={case[0]}, I={case[2]}A -> {temp:.1f}°C [{status}]")