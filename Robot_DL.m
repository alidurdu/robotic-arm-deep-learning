%%%%% Neural Network with Deep Learning Toolbox %%%%%%
clear; clc; close all;

%% ---------------- LOAD DATA ----------------
load('data.mat');

X = data_input;
Y = data_output;

%% ---------------- CREATE NETWORK ----------------
net = fitnet(2);   % 2 neuron hidden layer

%% ---------------- TRAINING ALGORITHM ----------------
net.trainFcn = 'trainlm';   % Levenberg-Marquardt

%% ---------------- ACTIVATION FUNCTIONS ----------------
net.layers{1}.transferFcn = 'tansig';   % hidden
net.layers{2}.transferFcn = 'purelin';  % output

%% ---------------- DATA DIVISION ----------------
net.divideParam.trainRatio = 0.7;
net.divideParam.valRatio = 0.15;
net.divideParam.testRatio = 0.15;

%% ---------------- TRAIN NETWORK ----------------
[net,tr] = train(net,X,Y);

%% ---------------- PREDICTION ----------------
Y_pred = net(X);

%% ---------------- PERFORMANCE PLOT ----------------
figure;
plotperform(tr);

%% ---------------- TRAINING STATE ----------------
figure;
plottrainstate(tr);

%% ---------------- ERROR HISTOGRAM ----------------
figure;
ploterrhist(Y - Y_pred);

%% ---------------- REGRESSION ----------------
figure;
plotregression(Y,Y_pred);

%% ---------------- COMPARISON ----------------
figure;

subplot(2,1,1);
plot(Y(1,:),'b'); hold on;
plot(Y_pred(1,:),'r--');
legend('True θ1','Predicted θ1');
title('Theta 1 (Toolbox)');
grid on;

subplot(2,1,2);
plot(Y(2,:),'b'); hold on;
plot(Y_pred(2,:),'r--');
legend('True θ2','Predicted θ2');
title('Theta 2 (Toolbox)');
grid on;