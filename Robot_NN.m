%%%%% Neural Network from Scratch %%%%%%
clear; clc; close all;

%% ---------------- LOAD DATA ----------------
load('data.mat');

X = data_input;    % Input: (Px, Py)
Y = data_output;   % Output: (θ1, θ2)

N = size(X,2);

%% ---------------- NETWORK STRUCTURE ----------------
input_size = 2;
hidden_size = 2;
output_size = 2;

%% ---------------- INITIALIZE WEIGHTS ----------------
W1 = rand(hidden_size, input_size);
b1 = rand(hidden_size,1);

W2 = rand(output_size, hidden_size);
b2 = rand(output_size,1);

%% ---------------- HYPERPARAMETERS ----------------
eta = 0.001;     % learning rate
epochs = 200;

error_history = zeros(1,epochs);

%% ---------------- TRAINING ----------------
for epoch = 1:epochs
    
    total_error = 0;
    
    for i = 1:N
        
        % -------- INPUT --------
        x = X(:,i);
        y_true = Y(:,i);
        
        % -------- FORWARD PASS --------
        z1 = W1*x + b1;
        a1 = tanh(z1);
        
        z2 = W2*a1 + b2;
        y_pred = z2;
        
        % -------- ERROR --------
        e = y_pred - y_true;
        total_error = total_error + sum(e.^2);
        
        % -------- BACKPROP --------
        dW2 = e * a1';
        db2 = e;
        
        da1 = W2' * e;
        dz1 = da1 .* (1 - tanh(z1).^2);
        
        dW1 = dz1 * x';
        db1 = dz1;
        
        % -------- UPDATE --------
        W1 = W1 - eta*dW1;
        b1 = b1 - eta*db1;
        
        W2 = W2 - eta*dW2;
        b2 = b2 - eta*db2;
        
    end
    
    error_history(epoch) = total_error;
    
end

%% ---------------- PLOT ERROR ----------------
figure;
plot(error_history,'LineWidth',2);
xlabel('Epoch');
ylabel('Error');
title('Training Error');
grid on;

%% ---------------- TEST (PREDICTION) ----------------
Y_pred = zeros(size(Y));

for i = 1:N
    
    x = X(:,i);
    
    z1 = W1*x + b1;
    a1 = tanh(z1);
    
    z2 = W2*a1 + b2;
    Y_pred(:,i) = z2;
    
end

%% ---------------- COMPARE RESULTS ----------------
figure;

subplot(2,1,1);
plot(Y(1,:),'b'); hold on;
plot(Y_pred(1,:),'r--');
legend('True θ1','Predicted θ1');
title('Theta 1 Comparison');
grid on;

subplot(2,1,2);
plot(Y(2,:),'b'); hold on;
plot(Y_pred(2,:),'r--');
legend('True θ2','Predicted θ2');
title('Theta 2 Comparison');
grid on;