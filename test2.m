%% 多模态PSO测试平台（完整版）
clc; clear; close all;

% ===== 测试函数定义 =====
test_funcs = {
    @(x) sum(x.^2, 2), "Unimodal Sphere";          % 单峰球函数
    @(x) min( sum((x-[1,1]).^2, 2), sum((x-[-1,-1]).^2, 2)+0.3 ), "Bimodal Valley";  % 双峰山谷
    @(x) sum(x.^4 - 16*x.^2 + 5*x, 2), "Multimodal Schwefel"; % 多峰Schwefel函数
    @(x) 20 + sum(x.^2 - 10*cos(2*pi*x), 2), "Rastrigin";     % Rastrigin函数
    @(x) -20*exp(-0.2*sqrt(0.5*sum(x.^2,2))) - exp(0.5*sum(cos(2*pi*x),2)) + 20 + exp(1), "Ackley" % Ackley函数
};

% ===== 参数设置 =====
n_particles = 80;
dim = 2;
search_range = [-5, 5];

% ===== 主测试循环 =====
for func_idx = 1:length(test_funcs)
    % 初始化
    [func, func_name] = test_funcs{func_idx,:};
    particles = search_range(1) + (search_range(2)-search_range(1)) * rand(n_particles, dim);
    fitness = func(particles);
    
    % 运行子种群划分
    [guides, best_pos, best_fit] = getSubswarmGuides(particles, fitness);
    
    % 可视化
    figure('Position',[100,100,1200,500], 'Name', func_name);
    
    % 子图1：函数曲面
    subplot(1,2,1);
    plotFunction(func, search_range);
    hold on;
    scatter3(particles(:,1), particles(:,2), fitness, 40, 'r', 'filled');
    title(['Function: ', func_name]);
    view(-30,60);
    
    % 子图2：子种群划分
    subplot(1,2,2);
    plotContour(func, search_range);
    hold on;
    scatter(particles(:,1), particles(:,2), 60, fitness, 'filled');
    colorbar;
    
    % 绘制引导关系
    for i = 1:n_particles
        plot([particles(i,1), guides(i,1)], [particles(i,2), guides(i,2)],...
             'Color',[0.3,0.3,1,0.3], 'LineWidth',0.5);
    end
    
    % 标记子种群最优
    scatter(best_pos(:,1), best_pos(:,2), 200, 'kx', 'LineWidth',2);
    title(sprintf('Subswarms Found: %d',length(best_fit)));
    
    
    % 打印结果
    fprintf('Test Function: %s\n', func_name);
    fprintf('Detected peaks: %d\n', length(best_fit));
    fprintf('Best fitness values:\n');
    disp(sort(best_fit));
end

%% 辅助函数
function plotFunction(func, range)
    [x,y] = meshgrid(linspace(range(1),range(2),50));
    z = func([x(:),y(:)]);
    z = reshape(z, size(x));
    surf(x,y,z,'EdgeColor','none');
    colormap(jet);
    xlabel('x1'); ylabel('x2'); zlabel('f(x)');
end

function plotContour(func, range)
    [x,y] = meshgrid(linspace(range(1),range(2),50));
    z = func([x(:),y(:)]);
    z = reshape(z, size(x));
    contour(x,y,z,20,'LineWidth',1);
    colormap(jet);
    xlabel('x1'); ylabel('x2');
end