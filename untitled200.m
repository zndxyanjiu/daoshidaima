% 数据准备（使用您提供的1-3行数据）
iterations = 1:1000;


% 截取前1000个数据点（确保长度一致）
y1 = xlsread('测试数据.xlsx','A11:ALL11');
y2 = xlsread('测试数据.xlsx','A12:ALL12');
y3 = xlsread('测试数据.xlsx','A13:ALL13');
% 创建图形（调整画布比例）
figure('Position', [100 100 900 500], 'Color', 'w');

% Nature/Science风格配色（调整饱和度）
colors = [
    0.49 0.18 0.56   % 紫
    0.00 0.45 0.74   % 蓝
    0.47 0.67 0.19   % 绿
    
];

% 绘制曲线（使用阶梯状下降曲线更清晰显示平台期）
lineWidth = 2.5;
p1 = stairs(iterations, y1, '-', 'Color', colors(1,:), 'LineWidth', lineWidth);
hold on;
p2 = stairs(iterations, y2, '-', 'Color', colors(2,:), 'LineWidth', lineWidth);
p3 = stairs(iterations, y3, '-', 'Color', colors(3,:), 'LineWidth', lineWidth);

% 添加最终值标记
final_values = [y1(end), y2(end), y3(end)];
scatter(1000*ones(1,3), final_values, 100, colors, 'filled', 'MarkerEdgeColor','k');

% 设置坐标轴
ax = gca;
ax.FontName = 'Arial';
ax.FontSize = 12;
ax.LineWidth = 1.5;
ax.Box = 'on';
grid on;
grid minor;
ax.GridLineStyle = ':';
ax.GridAlpha = 0.3;
% ax.XLim = [0 1000];
% ax.YLim = [1.2e8 1.35e8]; % 根据数据范围调整

% 标签和标题
xlabel('Iteration', 'FontSize', 14, 'FontWeight', 'bold');
ylabel('Fitness(million yuan)', 'FontSize', 14, 'FontWeight', 'bold');
% title('Fitness Curve of Three Optimization Modals', 'FontSize', 16, 'FontWeight', 'bold');

% 专业图例（添加最终值标注）
legend_text = {
    sprintf('Modal 1 '), 
    sprintf('Modal 2 '),
    sprintf('Modal 3 ')
};
legend(legend_text, 'Location', 'northeast', 'FontSize', 12, 'EdgeColor', 'none');

% 添加学术图表常见元素
% text(800, max(y1)*0.95, 'Stair-step Convergence', 'FontSize', 12, 'Color', [0.4 0.4 0.4]);

% 导出高分辨率图像
% exportgraphics(gcf, 'Optimization_Convergence.png', 'Resolution', 600);
