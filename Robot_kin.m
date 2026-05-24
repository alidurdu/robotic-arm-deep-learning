%%%%% Kinematic Model of a 2R Robot %%%%%%
clear; clc; close all;

%% ---------------- PARAMETERS ----------------
l1 = 0.5;   % Link 1 length (meters)
l2 = 0.5;   % Link 2 length (meters)

XO = 0;     % Base point
YO = 0;

D6 = 2;                 
T = 5 + D6;             % Total motion time
N = 100;    % Number of samples

t = linspace(0, T, N);

%% ---------------- ARRAYS ----------------
theta1 = zeros(1,N);
theta2 = zeros(1,N);

Px = zeros(1,N);
Py = zeros(1,N);

%% ---------------- COMPUTE DATA ----------------
for i = 1:N
    
    tau = t(i)/T;
    
    % Given equations
    theta1(i) = 53.13 - 73.55*(-2*tau^3 + 3*tau^2);
    theta2(i) = 36.87 + 32.05*(-2*tau^3 + 3*tau^2);
    
    % Forward kinematics (end-effector position)
    Px(i) = l1*cosd(theta1(i)) + l2*cosd(theta1(i)+theta2(i));
    Py(i) = l1*sind(theta1(i)) + l2*sind(theta1(i)+theta2(i));
    
end

%% ---------------- PLOT MOTION ----------------
figure;
for i = 1:N
    
    clf;
    
    % Joint positions
    x0 = XO; 
    y0 = YO;
    
    x1 = l1*cosd(theta1(i));
    y1 = l1*sind(theta1(i));
    
    x2 = Px(i);
    y2 = Py(i);
    
    % Plot robot
    plot([x0 x1 x2],[y0 y1 y2],'-o','LineWidth',2);
    hold on;
    
    % Path of end-effector
    plot(Px(1:i), Py(1:i), 'r--');
    
    axis equal;
    xlim([-1 1]);
    ylim([-1 1]);
    
    grid on;
    title('2R Robot Motion');
    
    drawnow;
    
end

%% ---------------- FINAL TRAJECTORY ----------------
figure;
plot(Px, Py, 'b','LineWidth',2);
xlabel('X Position (m)');
ylabel('Y Position (m)');
title('End-Effector Trajectory');
grid on;

%% ---------------- SAVE DATA ----------------
data_input = [Px; Py];          % Input: positions
data_output = [theta1; theta2]; % Output: angles

save('data.mat','data_input','data_output');

disp('Data successfully generated and saved as data.mat');