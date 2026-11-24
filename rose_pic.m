clc;
clear;
close all;

%% 参数定义
D = 400;                % 风机间距 (米)
n = 4;                  % 每行/列风机数 (4x4布局)
turbine_coords = zeros(n*n, 2); % 存储风机坐标

% 计算风机坐标
for i = 1:n
    for j = 1:n
        turbine_coords((i-1)*n + j, :) = [(j-1)*D, (i-1)*D];
    end
end

% 变电站坐标（中心位置）
substation = [1.5*D, 1.5*D];

%% 找到最近的4台风机
distances = vecnorm(turbine_coords - substation, 2, 2);
[~, closest_indices] = mink(distances, 4);
closest_turbines = turbine_coords(closest_indices, :);

%% 绘图1：基础布局
figure (1)
hold on;
% axis equal;
xlim([-D, n*D]);
ylim([-D, n*D]);


% 绘制风机
for i = 1:size(turbine_coords, 1)
   h=plot(turbine_coords(:,1), turbine_coords(:,2), 'o',...
    'MarkerFaceColor', 'b',... % 黑色填充
    'MarkerEdgeColor', 'b',... % 黑色边框
    'MarkerSize', 8);
end

% 绘制变电站
% plot(substation(1), substation(2), 'r^', 'MarkerSize', 12, 'LineWidth', 2);
% plot(substation(1), substation(2), 'o','MarkerFaceColor', "k", 'MarkerSize', 10);
 h=[h,plot(substation(1), substation(2), 'o',...
    'MarkerFaceColor', 'g',... % 黑色填充
    'MarkerEdgeColor', 'g',... % 黑色边框
    'MarkerSize', 8)];

%% 绘制双分支放射形拓扑
% 左侧组（第1-2列）
    h=[h,line([turbine_coords(1,1), turbine_coords(1+n,1)],...
         [turbine_coords(1,2), turbine_coords(1+n,2)],...
         'Color', "#4DBEEE", 'LineWidth', 1.5)];
for row = 2:n
    % 水平连接：列1 -> 列2
    line([turbine_coords(row,1), turbine_coords(row+n,1)],...
         [turbine_coords(row,2), turbine_coords(row+n,2)],...
         'Color', "#4DBEEE", 'LineWidth', 1.5);
end
h=[h,line([turbine_coords(5,1), turbine_coords(6,1)],...
         [turbine_coords(5,2), turbine_coords(6,2)],...
         'Color', "#77AC30", 'LineWidth', 1.5)];
line([turbine_coords(7,1), turbine_coords(8,1)],...
         [turbine_coords(7,2), turbine_coords(8,2)],...
         'Color', "#77AC30", 'LineWidth', 1.5);
% 右侧组（第3-4列）
for row = 1:n
    % 水平连接：列3 -> 列4
    line([turbine_coords(row+2*n,1), turbine_coords(row+3*n,1)],...
         [turbine_coords(row+2*n,2), turbine_coords(row+3*n,2)],...
         'Color', "#4DBEEE", 'LineWidth', 1.5);
end
line([turbine_coords(9,1), turbine_coords(10,1)],...
         [turbine_coords(9,2), turbine_coords(10,2)],...
         'Color', "#77AC30", 'LineWidth', 1.5);
line([turbine_coords(11,1), turbine_coords(12,1)],...
         [turbine_coords(11,2), turbine_coords(12,2)],...
         'Color', "#77AC30", 'LineWidth', 1.5);

% 变电站直接连接最近的4台风机
for i = 1:4
    h=[h,line([closest_turbines(i,1), substation(1)],...
         [closest_turbines(i,2), substation(2)],...
         'Color', "#EDB120", 'LineWidth', 1.5)];
end

legend(h([1,2,3,4,5]),'wind turbines', 'substation','thin cable','thick cable','thickest cable');

%% 绘制四分支放射形拓扑（新图）
figure(2)
hold on;
% axis equal;

xlim([-D, n*D]);
ylim([-D, n*D]);


% 绘制风机
for i = 1:size(turbine_coords, 1)
   h=plot(turbine_coords(:,1), turbine_coords(:,2), 'o',...
    'MarkerFaceColor', 'b',... % 黑色填充
    'MarkerEdgeColor', 'b',... % 黑色边框
    'MarkerSize', 8);
end

% 绘制变电站
% plot(substation(1), substation(2), 'r^', 'MarkerSize', 12, 'LineWidth', 2);
% plot(substation(1), substation(2), 'o','MarkerFaceColor', "k", 'MarkerSize', 10);
 h=[h,plot(substation(1), substation(2), 'o',...
    'MarkerFaceColor', 'g',... % 黑色填充
    'MarkerEdgeColor', 'g',... % 黑色边框
    'MarkerSize', 8)];

% 定义4个分支的机组
branch_groups = {[1 2 5 6], [3 4 7 8], [9 10 13 14], [11 12 15 16]};
colors = ['g', 'm', 'b', 'k'];

% 绘制各分支的水平连接
for b = 1:2
    group = branch_groups{b};
    % 分支内两两连接
    line([turbine_coords(group(1),1), turbine_coords(group(2),1)],...
         [turbine_coords(group(1),2), turbine_coords(group(2),2)],...
         'Color', "#4DBEEE", 'LineWidth', 1.5);
    % line([turbine_coords(group(3),1), turbine_coords(group(4),1)],...
    %      [turbine_coords(group(3),2), turbine_coords(group(4),2)],...
    %      'Color', colors(b), 'LineWidth', 1.5);
end
for b = 3:4
    group = branch_groups{b};
    % 分支内两两连接
    line([turbine_coords(group(1),1), turbine_coords(group(2),1)],...
         [turbine_coords(group(1),2), turbine_coords(group(2),2)],...
         'Color', "#77AC30", 'LineWidth', 1.5);
    % line([turbine_coords(group(3),1), turbine_coords(group(4),1)],...
    %      [turbine_coords(group(3),2), turbine_coords(group(4),2)],...
    %      'Color', colors(b), 'LineWidth', 1.5);
end
h=[h,line([turbine_coords(5,1), turbine_coords(9,1)],...
         [turbine_coords(5,2), turbine_coords(9,2)],...
         'Color', "#4DBEEE", 'LineWidth', 1.5)];
line([turbine_coords(8,1), turbine_coords(12,1)],...
         [turbine_coords(8,2), turbine_coords(12,2)],...
         'Color', "#4DBEEE", 'LineWidth', 1.5);
h=[h,line([turbine_coords(2,1), turbine_coords(6,1)],...
         [turbine_coords(2,2), turbine_coords(6,2)],...
         'Color', "#77AC30", 'LineWidth', 1.5)];
line([turbine_coords(3,1), turbine_coords(7,1)],...
         [turbine_coords(3,2), turbine_coords(7,2)],...
         'Color', "#77AC30", 'LineWidth', 1.5);
line([turbine_coords(13,1), turbine_coords(14,1)],...
         [turbine_coords(13,2), turbine_coords(14,2)],...
         'Color', "#4DBEEE", 'LineWidth', 1.5);
line([turbine_coords(15,1), turbine_coords(16,1)],...
         [turbine_coords(15,2), turbine_coords(16,2)],...
         'Color', "#4DBEEE", 'LineWidth', 1.5);
line([turbine_coords(10,1), turbine_coords(14,1)],...
         [turbine_coords(10,2), turbine_coords(14,2)],...
         'Color', "#77AC30", 'LineWidth', 1.5);
line([turbine_coords(11,1), turbine_coords(15,1)],...
         [turbine_coords(11,2), turbine_coords(15,2)],...
         'Color', "#77AC30", 'LineWidth', 1.5);

% 变电站直接连接最近的4台风机（红色虚线）

    h=[h,line([closest_turbines(1,1), substation(1)],...
         [closest_turbines(1,2), substation(2)],...
         'Color', "#EDB120", 'LineWidth', 1.5)];
line([closest_turbines(2,1), substation(1)],...
         [closest_turbines(2,2), substation(2)],...
         'Color', "#EDB120", 'LineWidth', 1.5);
for i = 3:4
    h=[h,line([closest_turbines(i,1), substation(1)],...
         [closest_turbines(i,2), substation(2)],...
         'Color', "#A2142F", 'LineWidth', 1.5)];
end

legend(h([1,2,3,4,5,6]),'wind turbines', 'substation','thinest cable','thin cable','thick cable','thickest cable');

%% 电缆长度计算（示例计算双分支方案）
% 水平电缆
left_horizontal_len = sum(vecnorm(turbine_coords(1:n,:) - turbine_coords(n+1:2*n,:), 2, 2));
right_horizontal_len = sum(vecnorm(turbine_coords(2*n+1:3*n,:) - turbine_coords(3*n+1:4*n,:), 2, 2));

% 变电站直连电缆
direct_len = sum(vecnorm(closest_turbines - substation, 2, 2));

total_len = left_horizontal_len + right_horizontal_len + direct_len;
disp(['双分支方案电缆总长度: ', num2str(total_len), ' 米']);
