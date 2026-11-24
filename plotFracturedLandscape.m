%% 小生境分组算法测试脚本
clear; clc; close all;

%% 1. 生成测试数据（Rastrigin多峰函数）
dim = 2;  % 选择2维便于可视化
N = 100;  % 粒子数量

% 生成初始种群（在[-5,5]范围内随机分布）
particles = 10 * rand(N, dim) - 5;

% 计算适应度（Rastrigin函数）
fitness = zeros(N, 1);
A = 10;  % Rastrigin参数
for i = 1:N
    x = particles(i, :);
    fitness(i) = A*dim + sum(x.^2 - A*cos(2*pi*x));
end

%% 2. 执行分组算法
[guides, subswarm_best_pos, subswarm_best_fit] = getSubswarmGuides(particles, fitness);

%% 3. 可视化准备
figure('Position', [100 100 1200 500]);

% 3D可视化
subplot(1,2,1);
hold on; grid on; view(3);
title('3D分组效果验证');
xlabel('X'); ylabel('Y'); zlabel('Fitness');

% 2D可视化
subplot(1,2,2);
hold on; grid on;
title('2D分组效果验证');
xlabel('X'); ylabel('Y');

% 准备颜色表（每个子群不同颜色）
colors = lines(size(subswarm_best_pos, 1));

% 用于存储各子群粒子索引
subswarms = cell(size(subswarm_best_pos, 1), 1);

%% 4. 绘制结果
% 首先找出哪些粒子属于哪个子群
for i = 1:N
    guide_pos = guides(i, :);
    for j = 1:size(subswarm_best_pos, 1)
        if all(guide_pos == subswarm_best_pos(j, :))
            subswarms{j} = [subswarms{j}, i];
            break;
        end
    end
end

% 绘制每个子群
for i = 1:length(subswarms)
    % 3D绘制
    subplot(1,2,1);
    scatter3(particles(subswarms{i}, 1), particles(subswarms{i}, 2), fitness(subswarms{i}), ...
            50, colors(i, :), 'filled', 'MarkerEdgeColor', 'k');
    
    % 绘制引导粒子（加黑色边框）
    [~, best_idx] = min(fitness(subswarms{i}));
    scatter3(particles(subswarms{i}(best_idx), 1), particles(subswarms{i}(best_idx), 2), ...
             fitness(subswarms{i}(best_idx)), 100, colors(i, :), 'filled', ...
             'MarkerEdgeColor', 'k', 'LineWidth', 2);
    
    % 2D绘制
    subplot(1,2,2);
    scatter(particles(subswarms{i}, 1), particles(subswarms{i}, 2), 50, ...
            colors(i, :), 'filled', 'MarkerEdgeColor', 'k');
    
    % 绘制引导粒子（加黑色边框）
    scatter(particles(subswarms{i}(best_idx), 1), particles(subswarms{i}(best_idx), 2), ...
            100, colors(i, :), 'filled', 'MarkerEdgeColor', 'k', 'LineWidth', 2);
end

%% 5. 添加功能表面（仅3D）
% 生成网格数据用于绘制函数表面
[xg, yg] = meshgrid(linspace(-5, 5, 50), linspace(-5, 5, 50));
zg = A*2 + (xg.^2 - A*cos(2*pi*xg)) + (yg.^2 - A*cos(2*pi*yg));

subplot(1,2,1);
surf(xg, yg, zg, 'FaceAlpha', 0.3, 'EdgeColor', 'none');
colormap(parula);
colorbar;
title(sprintf('3D分组效果 (共%d个子群)', length(subswarms)));

subplot(1,2,2);
title(sprintf('2D投影 (共%d个子群)', length(subswarms)));
legend('粒子分布', '引导粒子', 'Location', 'best');

%% 6. 添加统计信息
fprintf('===== 分组结果统计 =====\n');
fprintf('粒子总数: %d\n', N);
fprintf('形成的子群数量: %d\n', length(subswarms));
fprintf('各子群大小: \n');
disp(cellfun(@length, subswarms));

% 计算平均适应度改进
original_avg_fitness = mean(fitness);
grouped_avg_fitness = mean(subswarm_best_fit);
improvement = (original_avg_fitness - grouped_avg_fitness) / original_avg_fitness * 100;

fprintf('\n平均适应度改进: %.2f%%\n', improvement);
fprintf('最佳适应度: %.4f\n', min(fitness));
