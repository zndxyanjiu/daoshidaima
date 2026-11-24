FJ=27;
x(2:FJ+1)=xlsread('桂山数据.xlsx','A2:A28');
y(2:FJ+1)=xlsread('桂山数据.xlsx','B2:B28');
r=1;
[~,Ir,~]=Current1();
for j=1:4
    [S2b,rb,fitfp(j,r),~,~,Srb,~,~] = fit_ao(zbest(j,:),Ir,x,y);
end
% 
% 
% 
% 
% 
% 
% 
% 
% 
% 
% 
% 
% 
% 
% for i=1:4
%     [S2b,rb,AF(i),~,~,Srb,~,~] = fit_ao(zbest(i,:),Ir,x,y);
%     for j=1:length(Srb)-1
%         Srb(j)=Srb(j+1);
%     end
%     x(1)=zbest(i,FJ+1);
%     y(1)=zbest(i,FJ+2);
% 
%     figure(i)
%     scatter(x(2:FJ+1),y(2:FJ+1),5,'k');
%     hold on;
%     scatter(x(1),y(1),'g','filled');
%     for ii=1:length(x)
%         text(x(ii),y(ii),num2str(ii));
%     end
%     K=zeros(FJ+1,FJ+1);
%     for j=1:length(rb(1,:))
%         K(rb(1,j),rb(2,j))=1;
%     end
% 
%     T1=zeros(FJ+1,FJ+1);
% a1=find(Srb==1);
% b1=[];
% for i=1:length(a1)
% b1=[b1,(find(rb(2,:)==a1(i)+1))];
% end
% if ~isempty(b1)
% for i=1:length(b1)
% T1(rb(1,b1(i)),rb(2,b1(i)))=1;
% end
% end
% gplot(T1,[x',y'],'b');
% T2=zeros(FJ+1,FJ+1);
% a2=find(Srb==2);
% b2=[];
% for i=1:length(a2)
% b2=[b2,(find(rb(2,:)==a2(i)+1))];
% end
% if ~isempty(b2)
% for i=1:length(b2)
% T2(rb(1,b2(i)),rb(2,b2(i)))=1;
% end
% end
% gplot(T2,[x',y'],'g');
% T3=zeros(FJ+1,FJ+1);
% a3=find(Srb==3);
% b3=[];
% for i=1:length(a3)
% b3=[b3,(find(rb(2,:)==a3(i)+1))];
% end
% if ~isempty(b3)
% for i=1:length(b3)
% T3(rb(1,b3(i)),rb(2,b3(i)))=1;
% end
% end
% gplot(T3,[x',y'],'m');
% T4=zeros(FJ+1,FJ+1);
% a4=find(Srb==4);
% b4=[];
% for i=1:length(a4)
% b4=[b4,(find(rb(2,:)==a4(i)+1))];
% end
% if ~isempty(b4)
% for i=1:length(b4)
% T4(rb(1,b4(i)),rb(2,b4(i)))=1;
% end
% end
% gplot(T4,[x',y'],'y');
% T5=zeros(FJ+1,FJ+1);
% a5=find(Srb==5);
% b5=[];
% for i=1:length(a5)
% b5=[b5,(find(rb(2,:)==a5(i)+1))];
% end
% if ~isempty(b5)
% for i=1:length(b5)
% T5(rb(1,b5(i)),rb(2,b5(i)))=1;
% end
% end
% gplot(T5,[x',y'],'r');
% T6=zeros(FJ+1,FJ+1);
% a6=find(Srb==6);
% b6=[];
% for i=1:length(a6)
% b6=[b6,(find(rb(2,:)==a6(i)+1))];
% end
% if ~isempty(b6)
% for i=1:length(b6)
% T6(rb(1,b6(i)),rb(2,b6(i)))=1;
% end
% end
% gplot(T6,[x',y'],'k');
% 
% end